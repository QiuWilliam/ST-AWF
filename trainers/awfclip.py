import os.path as osp
from collections import OrderedDict
import math
import yaml

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from clip import clip
from clip import model_atp
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()


def load_clip_to_cpu(cfg, model_name='ViFi_CLIP'):
    backbone_name = cfg.MODEL.ARCH
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    
    if model_name == 'CLIP':
        vision_depth = 0
    else:
        vision_depth = cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_VISION
        
    design_details = {
        "trainer": model_name,
        "vision_depth": vision_depth,
        "language_depth": cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_TEXT,
        "vision_ctx": cfg.TRAINER.ViFi_CLIP.N_CTX_VISION,
        "language_ctx": cfg.TRAINER.ViFi_CLIP.N_CTX_TEXT
    }
    
    use_atp = cfg.TRAINER.ATPROMPT.USE_ATPROMPT

    print("=" * 50)
    print(f"Using Attribute Prompts (ATPROMPT): {use_atp}")
    if use_atp:
        print(f"Number of attributes: {cfg.TRAINER.ATPROMPT.ATT_NUM}")
    print("=" * 50)
    
    if use_atp:
        design_details["atprompt_num"] = cfg.TRAINER.ATPROMPT.ATT_NUM
        model = model_atp.build_model(state_dict or model.state_dict(), design_details)
    else:
        model = clip.build_model(state_dict or model.state_dict(), design_details)
    
    return model

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "a photo of a {}, a type of texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        x_full = x
        # take features from the eot embedding
        x_eos = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # tokenized_prompts.argmax(dim=-1) finds the index of the EOS token

        return x_eos, x_full


class VLPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, logger):
        super().__init__()
        dtype = clip_model.dtype
        self.use_prompt_stage = cfg.TRAINER.ViFi_CLIP.PROMPT_MODEL
        ctx_init = cfg.TRAINER.ViFi_CLIP.CTX_INIT
        ZS_evaluation = cfg.TRAINER.ViFi_CLIP.ZS_EVAL

        self.use_atp = cfg.TRAINER.ATPROMPT.USE_ATPROMPT
        self.atp_num = cfg.TRAINER.ATPROMPT.ATT_NUM

        if ZS_evaluation:
            text_aug = f"{{}}"
            tokenized_prompts = torch.cat([clip.tokenize(text_aug.format(c), context_length=77) for c in classnames])
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype).cuda()
            self.register_buffer("complete_text_embeddings", embedding)
            self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        elif self.use_prompt_stage:
            n_cls = len(classnames)
            # Make sure Language depth >= 1
            assert cfg.TRAINER.ViFi_CLIP.PROMPT_DEPTH_TEXT >= 1, "In VL prompting, Language prompt depth should be >=1" \
                                                        "\nPlease use VPT trainer if you want to learn only vision " \
                                                        "branch  "
            n_ctx = cfg.TRAINER.ViFi_CLIP.N_CTX_TEXT
            ctx_dim = clip_model.ln_final.weight.shape[0]

            if ctx_init and (n_ctx) <= 4:
                # use given words to initialize context vectors
                ctx_init = ctx_init.replace("_", " ")
                n_ctx = n_ctx
                prompt = clip.tokenize(ctx_init)
                with torch.no_grad():
                    embedding = clip_model.token_embedding(prompt).type(dtype)
                ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
                prompt_prefix = ctx_init
            else:
                # random initialization
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
                nn.init.normal_(ctx_vectors, std=0.02)
                prompt_prefix = " ".join(["X"] * n_ctx)
            
            logger.info(f"V-L design")
            logger.info(f'Initial text context: "{prompt_prefix}"')
            self.ctx = nn.Parameter(ctx_vectors)

            classnames = [name.replace("_", " ") for name in classnames]

            if self.use_atp:
                print("Loading attributes from JSON files for per-class prompt construction...")
                temporal_json_path = "/path/hmdb51_temporal.json"
                spatial_json_path = "/path/hmdb51_spatial.json"
                if not osp.exists(temporal_json_path):
                    raise FileNotFoundError(f"Dynamic attribute file not found at {temporal_json_path}")
                if not osp.exists(spatial_json_path):
                    raise FileNotFoundError(f"Static attribute file not found at {spatial_json_path}")
                
                import json
                with open(temporal_json_path, 'r') as f:
                    dynamic_attr_data = json.load(f)
                with open(spatial_json_path, 'r') as f:
                    static_attr_data = json.load(f)

                static_attrs = []
                dynamic_attrs = []
                static_attrs_1 = []
                static_attrs_2 = []
                dynamic_attrs_1 = []
                dynamic_attrs_2 = []
                
                for name in classnames:
                    key = name.lower()
                    dynamic_key = key
                    if dynamic_key not in dynamic_attr_data:
                        found_dynamic = False
                        for k in dynamic_attr_data.keys():
                            if k.lower().replace(" ", "") == dynamic_key.replace(" ", ""):
                                dynamic_key = k
                                found_dynamic = True
                                break
                        if not found_dynamic:
                            raise ValueError(f"Class '{name}' not found in JSON dynamic attribute file.")
                        else:
                            acts = dynamic_attr_data[dynamic_key]
                            if acts is None or len(acts) < 2:
                                raise ValueError(f"Class '{name}' does not have enough dynamic attributes in JSON (minimum 2 required).")
                            d1 = acts[0]
                            d2 = acts[1]
                    else:
                        acts = dynamic_attr_data[dynamic_key]
                        if acts is None or len(acts) < 2:
                            raise ValueError(f"Class '{name}' does not have enough dynamic attributes in JSON (minimum 2 required).")
                        d1 = acts[0]
                        d2 = acts[1]
                        
                    dynamic_attrs.append(" ".join([d1, d2]))
                    dynamic_attrs_1.append(d1)
                    dynamic_attrs_2.append(d2)

                    static_key = key
                    if static_key not in static_attr_data:
                        found_static = False
                        for k in static_attr_data.keys():
                            if k.lower().replace(" ", "") == static_key.replace(" ", ""):
                                static_key = k
                                found_static = True
                                break
                        if not found_static:
                            raise ValueError(f"Class '{name}' not found in JSON static attribute file.")
                        else:
                            objs = static_attr_data[static_key]
                            if objs is None or len(objs) < 2:
                                raise ValueError(f"Class '{name}' does not have enough static attributes in JSON (minimum 2 required).")
                            s1 = objs[0]
                            s2 = objs[1]
                    else:
                        objs = static_attr_data[static_key]
                        if objs is None or len(objs) < 2:
                            raise ValueError(f"Class '{name}' does not have enough static attributes in JSON (minimum 2 required).")
                        s1 = objs[0]
                        s2 = objs[1]
                    
                    static_attrs.append(" ".join([s1, s2]))
                    static_attrs_1.append(s1)
                    static_attrs_2.append(s2)

                self.atp_num = 2
                n_att1 = cfg.TRAINER.ATPROMPT.N_ATT1
                n_att2 = cfg.TRAINER.ATPROMPT.N_ATT2
                
                att_vectors_1 = torch.empty(n_att1, ctx_dim, dtype=dtype)
                nn.init.normal_(att_vectors_1, std=0.01)
                self.ctx_att1 = nn.Parameter(att_vectors_1)
                
                att_vectors_2 = torch.empty(n_att2, ctx_dim, dtype=dtype)
                nn.init.normal_(att_vectors_2, std=0.01)
                self.ctx_att2 = nn.Parameter(att_vectors_2)
                
                self.ctx_att3 = None
                self.n_att1 = n_att1
                self.n_att2 = n_att2
                self.n_att3 = 0

                def get_padded_tokens_and_embeddings(text_list, mode='middle'):
                    raw_tokens = clip.tokenize(text_list) # (N, 77)
                    batch_size = len(text_list)
                    
                    extracted_tokens_list = []
                    max_len = 0
                    valid_lengths = []
                    
                    for i in range(batch_size):
                        t = raw_tokens[i]
                        eos_idx = t.argmax().item()
                        
                        if mode == 'middle':
                            content = t[1:eos_idx]
                        elif mode == 'suffix':
                            content = t[1:eos_idx+1]
                        
                        extracted_tokens_list.append(content)
                        valid_lengths.append(len(content))
                        max_len = max(max_len, len(content))
                    
                    padded_tokens = torch.zeros(batch_size, max_len, dtype=torch.long).to(clip_model.token_embedding.weight.device)
                    
                    for i, content in enumerate(extracted_tokens_list):
                        padded_tokens[i, :len(content)] = content
                        
                    with torch.no_grad():
                        embeddings = clip_model.token_embedding(padded_tokens).type(dtype)
                    
                    valid_lengths_tensor = torch.tensor(valid_lengths, dtype=torch.long, device=clip_model.token_embedding.weight.device)
                        
                    return padded_tokens, embeddings, max_len, valid_lengths_tensor

                tokens_mid1, embed_mid1, len_mid1, valid_len_mid1 = get_padded_tokens_and_embeddings(static_attrs, mode='middle')
                self.register_buffer("token_middle1", embed_mid1, persistent=False)
                
                tokens_mid2, embed_mid2, len_mid2, valid_len_mid2 = get_padded_tokens_and_embeddings(dynamic_attrs, mode='middle')
                self.register_buffer("token_middle2", embed_mid2, persistent=False)
                
                _, _, _, valid_len_static1  = get_padded_tokens_and_embeddings(static_attrs_1,  mode='middle')
                _, _, _, valid_len_static2  = get_padded_tokens_and_embeddings(static_attrs_2,  mode='middle')
                _, _, _, valid_len_dynamic1 = get_padded_tokens_and_embeddings(dynamic_attrs_1, mode='middle')
                _, _, _, valid_len_dynamic2 = get_padded_tokens_and_embeddings(dynamic_attrs_2, mode='middle')
                
                suffix_texts = [f"{name}." for name in classnames]
                tokens_suffix, embed_suffix, len_suffix, _ = get_padded_tokens_and_embeddings(suffix_texts, mode='suffix')
                self.register_buffer("token_suffix", embed_suffix, persistent=False)
                
                sos_token = clip.tokenize([""])[0, 0].view(1, 1).to(clip_model.token_embedding.weight.device)  # [SOS]
                with torch.no_grad():
                    embed_prefix = clip_model.token_embedding(sos_token).type(dtype) # (1, 1, dim)
                embed_prefix = embed_prefix.expand(n_cls, -1, -1)
                self.register_buffer("token_prefix", embed_prefix, persistent=False)

                total_len = 1 + n_att1 + len_mid1 + n_att2 + len_mid2 + n_ctx + len_suffix
                if total_len > 77:
                    raise ValueError(
                        "Constructed ATP prompt length exceeds CLIP limit 77: "
                        f"total_len={total_len} "
                        f"(1 + n_att1={n_att1} + len_mid1={len_mid1} + "
                        f"n_att2={n_att2} + len_mid2={len_mid2} + "
                        f"n_ctx={n_ctx} + len_suffix={len_suffix}). "
                        "Please reduce the prompt/context lengths or shorten the attribute text."
                    )
                
                final_tokens = torch.zeros(n_cls, 77, dtype=torch.long).to(clip_model.token_embedding.weight.device)

                self.register_buffer("static_mask_1",  torch.zeros(n_cls, 77, dtype=dtype), persistent=False)
                self.register_buffer("static_mask_2",  torch.zeros(n_cls, 77, dtype=dtype), persistent=False)
                self.register_buffer("dynamic_mask_1", torch.zeros(n_cls, 77, dtype=dtype), persistent=False)
                self.register_buffer("dynamic_mask_2", torch.zeros(n_cls, 77, dtype=dtype), persistent=False)

                sos_id = 49406 
                final_tokens[:, 0] = sos_id
                
                curr_pos = 1
                curr_pos += n_att1 # Ctx1
                
                final_tokens[:, curr_pos : curr_pos + len_mid1] = tokens_mid1 # Mid1
                for i in range(n_cls):
                    a1_end = curr_pos + valid_len_static1[i]
                    a2_end = a1_end  + valid_len_static2[i]
                    self.static_mask_1[i, curr_pos : a1_end] = 1.0
                    self.static_mask_2[i, a1_end  : a2_end] = 1.0

                curr_pos += len_mid1

                curr_pos += n_att2 # Ctx2
                
                final_tokens[:, curr_pos : curr_pos + len_mid2] = tokens_mid2 # Mid2
                for i in range(n_cls):
                    d1_end = curr_pos + valid_len_dynamic1[i]
                    d2_end = d1_end  + valid_len_dynamic2[i]
                    self.dynamic_mask_1[i, curr_pos : d1_end] = 1.0
                    self.dynamic_mask_2[i, d1_end  : d2_end] = 1.0

                curr_pos += len_mid2
                
                curr_pos += n_ctx # Ctx
                
                final_tokens[:, curr_pos : curr_pos + len_suffix] = tokens_suffix # Suffix
                
                self.tokenized_prompts = final_tokens
                
                prefix_len = 1 + n_att1 + len_mid1 + n_att2 + len_mid2
                
                print(f"Updating CLIP transformer blocks with text_prompt_prefix_len = {prefix_len}")
                
                for block in clip_model.transformer.resblocks:
                    if hasattr(block, 'add_prompt') and block.add_prompt and block.text_layer:
                        block.text_prompt_prefix_len = prefix_len

                print(f"Example Prompt Structure (Class 0): Static='{static_attrs[0]}', Dynamic='{dynamic_attrs[0]}'")

            else:
                prompts = [prompt_prefix + " " + name + "." for name in classnames]
                tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
                with torch.no_grad():
                    embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
                self.register_buffer("token_prefix", embedding[:, :1, :])
                self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
                self.tokenized_prompts = tokenized_prompts

            clip_model_ = load_clip_to_cpu(cfg)
            clip_model_.cuda()

            temp = CUSTOM_TEMPLATES["UCF101"]
            prompts_ = [temp.format(c.replace("_", " ")) for c in classnames]
            prompts_ = torch.cat([clip.tokenize(p) for p in prompts_])
            prompts_ = prompts_.cuda()

            with torch.no_grad():
                text_features = clip_model_.encode_text(prompts_)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            self.text_features = text_features
            self.n_cls = n_cls
        else:
            # No prompting
            ctx_init = ctx_init.replace("_", " ")
            prompt_prefix = ctx_init
            prompts = [prompt_prefix + " " + name + "." for name in classnames]
            tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
            self.register_buffer("complete_text_embeddings", embedding)
            self.tokenized_prompts = tokenized_prompts

    def construct_prompts(self, ctx, prefix, suffix, label=None, ctx_att1=None, middle_attribute1=None, ctx_att2=None, middle_attribute2=None, ctx_att3=None, middle_attribute3=None):
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]
            if middle_attribute1 is not None: middle_attribute1 = middle_attribute1[label]
            if middle_attribute2 is not None: middle_attribute2 = middle_attribute2[label]

        if self.use_atp:
            if self.atp_num == 1:
                prompts = torch.cat([prefix, ctx_att1, middle_attribute1, ctx, suffix], dim=1)
            elif self.atp_num == 2:
                prompts = torch.cat([prefix, ctx_att1, middle_attribute1, ctx_att2, middle_attribute2, ctx, suffix], dim=1)
            elif self.atp_num == 3:
                prompts = torch.cat([prefix, ctx_att1, middle_attribute1, ctx_att2, middle_attribute2, ctx_att3, middle_attribute3, ctx, suffix], dim=1)
        else:
            prompts = torch.cat([prefix, ctx, suffix], dim=1)

        current_len = prompts.shape[1]
        target_len = 77
        if current_len < target_len:
            pad_len = target_len - current_len
            # prompts shape: [batch_size, seq_len, dim]
            padding = torch.zeros(prompts.shape[0], pad_len, prompts.shape[2], dtype=prompts.dtype, device=prompts.device)
            prompts = torch.cat([prompts, padding], dim=1)
        elif current_len > target_len:
            raise ValueError(
                f"Prompt embedding length {current_len} exceeds CLIP limit {target_len}. "
                "Prompt construction should fail fast instead of truncating. "
                "Please reduce the prompt/context lengths or shorten the attribute text."
            )

        return prompts
    
    def forward(self):
        if self.use_prompt_stage:
            prefix = self.token_prefix
            suffix = self.token_suffix
            ctx = self.ctx
            
            if self.use_atp:
                ctx_att1 = self.ctx_att1
                ctx_att2 = self.ctx_att2
                ctx_att3 = self.ctx_att3
            
            if ctx.dim() == 2:
                ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
                if self.use_atp:
                    ctx_att1 = ctx_att1.unsqueeze(0).expand(self.n_cls, -1, -1)
                    ctx_att2 = ctx_att2.unsqueeze(0).expand(self.n_cls, -1, -1)
                    if self.atp_num == 3:
                        ctx_att3 = ctx_att3.unsqueeze(0).expand(self.n_cls, -1, -1)
            
            if self.use_atp:
                if self.atp_num == 1:
                    prompts = self.construct_prompts(ctx, prefix, suffix, None, ctx_att1, self.token_middle1)
                elif self.atp_num == 2:
                    prompts = self.construct_prompts(ctx, prefix, suffix, None, ctx_att1, self.token_middle1, ctx_att2, self.token_middle2)
                elif self.atp_num == 3:
                    prompts = self.construct_prompts(ctx, prefix, suffix, None, ctx_att1, self.token_middle1, ctx_att2, self.token_middle2, ctx_att3, self.token_middle3)
            else:
                prompts = self.construct_prompts(ctx, prefix, suffix)
        else:
            prompts = self.complete_text_embeddings

        return prompts


class StaticAttributeFusion(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.attr_to_video = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.video_to_attr = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_attr_q   = nn.LayerNorm(embed_dim)
        self.ln_video_kv = nn.LayerNorm(embed_dim)
        self.ln_attr_ffn = nn.LayerNorm(embed_dim)
        self.ln_video_q  = nn.LayerNorm(embed_dim)
        self.ln_attr_ctx = nn.LayerNorm(embed_dim)
        self.ln_video_ffn= nn.LayerNorm(embed_dim)

        self.attr_ffn  = nn.Linear(embed_dim, embed_dim)
        self.video_ffn = nn.Linear(embed_dim, embed_dim)

        nn.init.constant_(self.attr_to_video.out_proj.weight, 0.0)
        nn.init.constant_(self.attr_to_video.out_proj.bias,   0.0)
        nn.init.constant_(self.video_to_attr.out_proj.weight, 0.0)
        nn.init.constant_(self.video_to_attr.out_proj.bias,   0.0)
        nn.init.constant_(self.attr_ffn.weight,  0.0)
        nn.init.constant_(self.attr_ffn.bias,    0.0)
        nn.init.constant_(self.video_ffn.weight, 0.0)
        nn.init.constant_(self.video_ffn.bias,   0.0)

        self.attr_attn_gate  = nn.Parameter(torch.tensor(0.001))
        self.attr_ffn_gate   = nn.Parameter(torch.tensor(0.001))
        self.video_attn_gate = nn.Parameter(torch.tensor(0.001))
        self.video_ffn_gate  = nn.Parameter(torch.tensor(0.001))
        self.output_gate     = nn.Parameter(torch.tensor(0.01))

    def forward(self, static_attr_features, video_features_pooled):
        video = video_features_pooled.unsqueeze(1)
        attrs = static_attr_features  # [B, N_cls, D]

        attr_ctx, _ = self.attr_to_video(
            query=self.ln_attr_q(attrs),
            key=self.ln_video_kv(video),
            value=self.ln_video_kv(video),
            need_weights=False,
        )
        attr_ctx = attrs + torch.tanh(self.attr_attn_gate) * attr_ctx
        attr_ctx = attr_ctx + torch.tanh(self.attr_ffn_gate) * self.attr_ffn(self.ln_attr_ffn(attr_ctx))
        # attr_ctx: [B, N_cls, D]

        video_ctx, _ = self.video_to_attr(
            query=self.ln_video_q(video),
            key=self.ln_attr_ctx(attr_ctx),
            value=self.ln_attr_ctx(attr_ctx),
            need_weights=False,
        )
        video_ctx = video + torch.tanh(self.video_attn_gate) * video_ctx
        video_ctx = video_ctx + torch.tanh(self.video_ffn_gate) * self.video_ffn(self.ln_video_ffn(video_ctx))

        static_guidance = video_ctx.squeeze(1)  # [B, D]
        return static_guidance, torch.tanh(self.output_gate)


class DynamicAttributeFusion(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.diff_gate = nn.Parameter(torch.tensor(0.01))

        self.attr_to_video = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.video_to_attr = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_attr_q   = nn.LayerNorm(embed_dim)
        self.ln_video_kv = nn.LayerNorm(embed_dim)
        self.ln_attr_ffn = nn.LayerNorm(embed_dim)
        self.ln_video_q  = nn.LayerNorm(embed_dim)
        self.ln_attr_ctx = nn.LayerNorm(embed_dim)
        self.ln_video_ffn= nn.LayerNorm(embed_dim)

        self.attr_ffn  = nn.Linear(embed_dim, embed_dim)
        self.video_ffn = nn.Linear(embed_dim, embed_dim)

        nn.init.constant_(self.attr_to_video.out_proj.weight, 0.0)
        nn.init.constant_(self.attr_to_video.out_proj.bias,   0.0)
        nn.init.constant_(self.video_to_attr.out_proj.weight, 0.0)
        nn.init.constant_(self.video_to_attr.out_proj.bias,   0.0)
        nn.init.constant_(self.attr_ffn.weight,  0.0)
        nn.init.constant_(self.attr_ffn.bias,    0.0)
        nn.init.constant_(self.video_ffn.weight, 0.0)
        nn.init.constant_(self.video_ffn.bias,   0.0)

        self.attr_attn_gate  = nn.Parameter(torch.tensor(0.001))
        self.attr_ffn_gate   = nn.Parameter(torch.tensor(0.001))
        self.video_attn_gate = nn.Parameter(torch.tensor(0.001))
        self.video_ffn_gate  = nn.Parameter(torch.tensor(0.001))
        self.output_gate     = nn.Parameter(torch.tensor(0.01))

    def forward(self, dynamic_attr_features, video_frames):
        B, T, D = video_frames.shape

        frame_diff = video_frames[:, 1:, :] - video_frames[:, :-1, :]
        zero_diff = torch.zeros(B, 1, D, device=video_frames.device, dtype=video_frames.dtype)
        frame_diff = torch.cat([zero_diff, frame_diff], dim=1)
        video_enhanced = video_frames + torch.tanh(self.diff_gate) * frame_diff

        attrs = dynamic_attr_features  # [B, N_cls, D]

        attr_ctx, _ = self.attr_to_video(
            query=self.ln_attr_q(attrs),
            key=self.ln_video_kv(video_enhanced),
            value=self.ln_video_kv(video_enhanced),
            need_weights=False,
        )
        attr_ctx = attrs + torch.tanh(self.attr_attn_gate) * attr_ctx
        attr_ctx = attr_ctx + torch.tanh(self.attr_ffn_gate) * self.attr_ffn(self.ln_attr_ffn(attr_ctx))
        # attr_ctx: [B, N_cls, D]

        video_ctx, _ = self.video_to_attr(
            query=self.ln_video_q(video_enhanced),
            key=self.ln_attr_ctx(attr_ctx),
            value=self.ln_attr_ctx(attr_ctx),
            need_weights=False,
        )
        video_ctx = video_enhanced + torch.tanh(self.video_attn_gate) * video_ctx
        video_ctx = video_ctx + torch.tanh(self.video_ffn_gate) * self.video_ffn(self.ln_video_ffn(video_ctx))
        # video_ctx: [B, T, D]

        dynamic_guidance = video_ctx.mean(dim=1)  # [B, D]
        return dynamic_guidance, torch.tanh(self.output_gate)



class ViFiCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model, clip_model_zero_shot, logger):
        super().__init__()
        self.prompt_learner = VLPromptLearner(cfg, classnames, clip_model, logger)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.ori_embedding = self.prompt_learner.text_features
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.image_encoder_clip = clip_model_zero_shot.visual
        self.image_encoder_clip.cuda()
        for param in self.image_encoder_clip.parameters():
            param.requires_grad = False
        
        self.static_fusion = StaticAttributeFusion(
            embed_dim=512,
            num_heads=8,
            dropout=0.1
        ).to(clip_model.dtype)
        
        self.dynamic_fusion = DynamicAttributeFusion(
            embed_dim=512,
            num_heads=8,
            dropout=0.1
        ).to(clip_model.dtype)
        
        
        logger.info("  - Static Branch: Cross Attention with per-video similarity-weighted attrs (scene/object)")
        logger.info("  - Dynamic Branch: Frame Diff + Cross Attention with per-video weighted attrs (action/motion)")
        logger.info("  - Pure residual form: output = original + α*static + β*dynamic")

    def _compute_attr_weights(self, frame_features, attr_features,
                              temperature=0.1, topk_ratio=0.5):

        frames = frame_features.float()                            # [B, T, D]
        attr_f = attr_features.float()                             # [N_cls, N_attr, D]
        T = frames.shape[1]

        frames_norm = F.normalize(frames, dim=-1)                  # [B, T, D]
        attr_norm   = F.normalize(attr_f, dim=-1)                  # [N_cls, N_attr, D]

        cosine_sim = torch.einsum("btd,cpd->bctp", frames_norm, attr_norm)

        topk = min(max(math.ceil(T * topk_ratio), 1), T)
        topk_scores = cosine_sim.topk(k=topk, dim=2).values        # [B, N_cls, topk, N_attr]
        prompt_scores = topk_scores.mean(dim=2)                    # [B, N_cls, N_attr]

        weights = F.softmax(prompt_scores / temperature, dim=-1)   # [B, N_cls, N_attr]
        pooled  = torch.einsum("bcp,cpd->bcd", weights, attr_f)    # [B, N_cls, D]

        return pooled.to(frame_features.dtype)

    def forward(self, image):
        tokenized_prompts = self.tokenized_prompts
        text_features_old = self.ori_embedding
        logit_scale = self.logit_scale.exp()
        prompts = self.prompt_learner()

        b, t, c, h, w = image.size()
        image = image.reshape(-1, c, h, w)
        image_features_raw = self.image_encoder(image.type(self.dtype))
        image_features_frames = image_features_raw.view(b, t, -1)  # [B, T, D]
        image_features = image_features_frames.mean(dim=1, keepdim=False)  # [B, D]

        # with torch.no_grad():
        #     image_features_clip = self.image_encoder_clip(image.type(self.dtype))
        #     image_features_clip = image_features_clip.view(b, t, -1).mean(dim=1, keepdim=False)
        #     image_features_clip = image_features_clip / image_features_clip.norm(dim=-1, keepdim=True)

        # image_features = image_features.view(b, t, -1).mean(dim=1, keepdim=False)
        text_features, text_sequence_full = self.text_encoder(prompts, tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # text_features_old = text_features_old / text_features_old.norm(dim=-1, keepdim=True)
        
        # zero_shot_logits = logit_scale * image_features_clip @ text_features_old.t()
        

        def _masked_pool(mask_2d):
            m = mask_2d.unsqueeze(-1)              # [N_cls, 77, 1]
            feat = (text_sequence_full * m).sum(dim=1) / (m.sum(dim=1) + 1e-8)  # [N_cls, D]
            feat = feat @ self.text_encoder.text_projection
            return F.normalize(feat, dim=-1)       # [N_cls, D]

        sf1 = _masked_pool(self.prompt_learner.static_mask_1)   # [N_cls, D]
        sf2 = _masked_pool(self.prompt_learner.static_mask_2)   # [N_cls, D]
        df1 = _masked_pool(self.prompt_learner.dynamic_mask_1)  # [N_cls, D]
        df2 = _masked_pool(self.prompt_learner.dynamic_mask_2)  # [N_cls, D]

        # Stack: [N_cls, N_attr, D]
        static_feat_stack  = torch.stack([sf1, sf2], dim=1)   # [N_cls, 2, D]
        dynamic_feat_stack = torch.stack([df1, df2], dim=1)   # [N_cls, 2, D]

        static_feat_pooled  = self._compute_attr_weights(image_features_frames, static_feat_stack)
        dynamic_feat_pooled = self._compute_attr_weights(image_features_frames, dynamic_feat_stack)


        static_guidance, static_gate = self.static_fusion(
            static_attr_features=static_feat_pooled,   # [B, N_cls, D]
            video_features_pooled=image_features       # [B, D]
        )

        dynamic_guidance, dynamic_gate = self.dynamic_fusion(
            dynamic_attr_features=dynamic_feat_pooled, # [B, N_cls, D]
            video_frames=image_features_frames         # [B, T, D]
        )
        
        
        orig_norm = image_features.norm(dim=-1, keepdim=True)
        static_guidance = F.normalize(static_guidance, dim=-1) * orig_norm
        dynamic_guidance = F.normalize(dynamic_guidance, dim=-1) * orig_norm
        
        image_features = image_features + static_gate * static_guidance + dynamic_gate * dynamic_guidance
        
        image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)

        logits = logit_scale * image_features @ text_features.t()

        # LCC Regularization
        # alpha_min, alpha_max = 0.0, 0.6
        # alpha = (alpha_max - alpha_min) * torch.rand(1, device=image.device) + alpha_min
        
        # text_features_mixed = (1 - alpha) * text_features + alpha * text_features_old
        # text_features_mixed = text_features_mixed / text_features_mixed.norm(dim=-1, keepdim=True)
        
        # image_features_mixed = (1 - alpha) * image_features + alpha * image_features_clip
        # image_features_mixed = image_features_mixed / image_features_mixed.norm(dim=-1, keepdim=True)
        
        # logits_text = logit_scale * image_features @ text_features_mixed.t()
        # logits_image = logit_scale * image_features_mixed @ text_features.t()
        # logits_lcc = logit_scale * image_features_mixed @ text_features_mixed.t()

        # cossim_reg_img = 1 - torch.mean(F.cosine_similarity(image_features, image_features_clip, dim=1))
        # cossim_reg_txt = 1 - torch.mean(F.cosine_similarity(text_features, text_features_old, dim=1))

        # temperature = 2.0
        # kl_loss = F.kl_div(
        #     F.log_softmax(logits / temperature, dim=1),
        #     F.softmax(zero_shot_logits / temperature, dim=1),
        #     reduction='batchmean'
        # ) * (temperature ** 2)

        # inference_alpha = 0.3
        # logits = (1 - inference_alpha) * logits + inference_alpha * zero_shot_logits
        return logits
        return logits_lcc, cossim_reg_img, cossim_reg_txt, kl_loss, logits_lcc, logits_text, logits_image


def returnCLIP(config, logger=None, class_names=None):
    logger.info(f"Loading CLIP (backbone: {config.MODEL.ARCH})")
    clip_model = load_clip_to_cpu(config)
    clip_model_zero_shot = load_clip_to_cpu(config, model_name='CLIP')

    logger.info("Building ViFi-CLIP CLIP")
    model = ViFiCLIP(config, class_names, clip_model, clip_model_zero_shot, logger)

    if config.TRAINER.ViFi_CLIP.PROMPT_MODEL:
        logger.info("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"
        for name, param in model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                elif "static_fusion" in name or "dynamic_fusion" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
    else:
        # Now need to control freezing of CLIP for fine-tuning
        train_complete_clip = config.TRAINER.ViFi_CLIP.USE
        if train_complete_clip == "both":
            logger.info("Turning on gradients for COMPLETE ViFi-CLIP model")
            for name, param in model.named_parameters():
                param.requires_grad_(True)
        else:
            if train_complete_clip == "image":
                logger.info("Turning on gradients for image side the ViFi-CLIP model")
                for name, param in model.named_parameters():
                    if "image_encoder" in name:  # replace by "text_encoder" incase you want to freeze text
                        param.requires_grad_(True)
                    else:
                        param.requires_grad_(False)
            else:
                logger.info("Turning on gradients for TEXT side the ViFi-CLIP model")
                for name, param in model.named_parameters():
                    if "text_encoder" in name:  # replace by "text_encoder" incase you want to freeze text
                        param.requires_grad_(True)
                    else:
                        param.requires_grad_(False)
    # Double check
    enabled = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            enabled.add(name)
    logger.info(f"Parameters to be updated: {enabled}")
    logger.info(f"Total learnable items: {len(enabled)}")
    model.float()
    return model
