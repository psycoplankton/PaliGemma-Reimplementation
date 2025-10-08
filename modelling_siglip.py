from typing import Optional, Tuple
import torch
import torch.nn as nn

class SiglipVisionConfig:
    def __init__(
        self, 
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12, 
        num_attention_heads=12,
        num_channels=3,
        image_size=224,
        patch_size=16,
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
        num_image_tokens: int = None,
        **kwargs
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.num_image_tokens = num_image_tokens

class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embeddings = nn.Conv2d(
            in_channels = config.num_channels,
            out_channels=self.embed_dim, 
            kernel_size=self.patch_size, #embeds a `patch_size` sized patch of the input image at once. 
            stride=self.patch_size, #stride equal to patch size implies all the image patches are independently processed
            padding="valid" #Indicates no padding is added
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer(
            name="position_ids",
            tensor=torch.arange(self.num_positions).expand((1, -1)),
            persistent=False

        )
    
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        _, _, height, width = pixel_values.shape # (Pixel values) -> [Batch, Channels, height, widht]
        # Step 1: 
        # extract the patch embeddings from the image.
        # the output from patch embeddings will be of shape (batch, embed_dim, num_patches_h, num_patches_w)
        # where (num_patches_h = height // patch_size) and (num_patches_w = width // patch_size)
        patch_embeds = self.patch_embeddings(pixel_values)
        # Step 2: 
        # flatten the patch_embeds from (batch, embed_dim, num_patches_h, num_patches_w) to (batch, embed_dim, num_patches)
        embeddings = patch_embeds.flatten(2)
        # Step 3:
        # transpose the embeddings vector from (batch, embed_dim, num_patches) to (batch, num_patches, embed_dim)
        embeddings = embeddings.transpose(1, 2)
        # Step 4:
        # Add positional encoding
        embeddings = embeddings + self.position_embedding(self.position_ids)
        return embeddings

class SiglipMLP(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, intermediate_dim]
        hidden_states = self.fc1(hidden_states)
        # [batch, num_patches, intermediate_dim] ==> [batch, num_patches, intermediate_dim]
        hidden_states = nn.functional.gelu(hidden_states, approximate='tanh')
        # [batch, num_patches, intermediate_dim] ==> [batch, num_patches, embed_dim]
        hidden_states = self.fc2(hidden_states)
        return hidden_states

class SiglipAttention(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5 # scaling factor in attention
        self.dropout = config.attention_dropout

        self.k_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.q_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.v_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self,
                hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states -> [batch, num_patches, embed_dim]
        batch_size, seq_len, _, _ = hidden_states.size()
        # query states: [batch, num_patches, embed_dim]
        query_states = self.q_proj(hidden_states)
        # query states: [batch, num_patches, embed_dim]
        key_states = self.k_proj(hidden_states)
        # query states: [batch, num_patches, embed_dim]
        value_states = self.v_proj(hidden_states)

        # Reshaping the query, key, value states for each head
        # query states: [batch, num_patches, embed_dim] ==> [batch, num_heads, num_patches, head_dim]
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # query states: [batch, num_patches, embed_dim] ==> [batch, num_heads, num_patches, head_dim]
        key_states = key_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # query states: [batch, num_patches, embed_dim] ==> [batch, num_heads, num_patches, head_dim]
        value_states = value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_weights = (torch.matmul(query_states, key_states.transpose(2, 3)) * self.scale)

        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, seq_len)}, but is"
                f"{attn_weights.size()}"
            )
        # Apply softmax on attention weights (last dim) to convert them into scores between 0 and 1.
        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        # apply dropout only during training
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        # Multiply the attention weights by the value states
        # attn_output ==> [batch, num_heads, num_patches, head_dim]
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (batch_size, self.num_heads, seq_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(batch_size, self.num_heads, seq_len, self.head_dim)} but is"
                f"{attn_output.size()}"
            )
        # attn_output ==> [batch, num_heads, num_patches, head_dim] -> [batch, num_patches, num_heads, head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        # [batch, num_patches, num_heads, head_dim] -> [batch, num_patches, embed_dim]
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output) # this matrix allows mixing the of results of different heads after concatenation

        return attn_output, attn_weights 


class SiglipVisionEncoder(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [SiglipVisionEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
    
    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        # input_embeds -> [batch, num_patchs, embed_dim]
        hidden_states = input_embeds
        for encoder_layer in self.layer:
            # [batch, num_patchs, embed_dim] -> [batch, num_patchs, embed_dim]
            hidden_states = encoder_layer(hidden_states)
        
        return hidden_states


class SiglipVisionEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = SiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        
    def forward(self, 
                hidden_states: torch.Tensor
                ) -> torch.Tensor:
        # residual -> [Batch, num_patches, embed_dim]
        residual = hidden_states
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim] 
        hidden_states = self.layer_norm1(hidden_states)
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim]
        hidden_states, _ = self.self_attn(hidden_states)
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim]
        hidden_states = residual + hidden_states
        # residual -> [Batch, num_patches, embed_dim]
        residual = hidden_states 
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim] 
        hidden_states = self.layer_norm2(hidden_states)
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim] 
        hidden_states = self.mlp(hidden_states)
        # [batch, num_patches, embed_dim] ==> [batch, num_patches, embed_dim]
        hidden_states = residual + hidden_states
        return hidden_states
        


class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipVisionEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # (Pixel values) -> [Batch, Channels, height, widht]  ===> (last_hidden_state) -> [Batch, num_tokens, emb_dim]
        hidden_states = self.embeddings(pixel_values)
        last_hidden_state = self.encoder(input_embeds=hidden_states) 
        last_hidden_state = self.post_layernorm(last_hidden_state)
        return last_hidden_state

class SiglipVisionModel(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values) -> Tuple:
        # [Batch, Channels, height, widht]  ->  [Batch, num_tokens, emb_dim]
        return self.vision_model(pixel_values=pixel_values)