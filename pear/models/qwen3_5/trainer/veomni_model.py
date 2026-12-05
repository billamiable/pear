from itertools import accumulate

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.vision_utils import get_vision_interpolation_indices_and_weights

from verl.models.transformers.monkey_patch import patch_vlm_for_ulysses_input_slicing
from verl.models.transformers.qwen3_5 import patch_vision_model_for_ulysses_sharding, qwen3_5_base_forward


class VeOmniModel:
    """PEAR's patches of VeOmni's Qwen3.5 model code, as verl's apply_monkey_patch patches HF's: the model takes
    verl's inputs, the image features merged into the whole sequence's embeddings, each sequence-parallel rank
    encoding whole images, the text model's inputs sliced on entry."""

    @classmethod
    def install(cls, model) -> None:
        """Patch the classes of the model's base, text model and vision tower."""
        base = model.model
        type(base).forward = qwen3_5_base_forward
        patch_vlm_for_ulysses_input_slicing(type(base.language_model))

        # VeOmni's own forward pads and slices the patches over the ranks whenever its sequence parallelism is on
        vision_model_cls = type(base.visual)
        vision_model_cls.forward = cls.vision_forward
        patch_vision_model_for_ulysses_sharding(vision_model_cls)

    @staticmethod
    def vision_forward(self, hidden_states, grid_thw, **kwargs) -> BaseModelOutputWithPooling:
        """VeOmni's vision tower forward on whole images, without its sequence-parallel padding and slicing, its
        position embeddings interpolated as HF's model code interpolates them."""
        # the interpolation of HF's model code (its taps and weights, summed): VeOmni's own bilinear sum rounds
        # differently
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(indices) * weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        # the attention's segments: one per frame
        grid_thw_list = grid_thw.tolist()
        frame_ends = accumulate(height * width for frame_n, height, width in grid_thw_list for _ in range(frame_n))
        cu_seqlens = torch.tensor([0, *frame_ends], device=hidden_states.device, dtype=torch.int32)

        # the rotary position embeddings, as their cos and sin
        rotary_pos_emb = self.rot_pos_emb(grid_thw_list).reshape(hidden_states.shape[0], -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        for block in self.blocks:
            hidden_states = block(
                hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs
            )

        return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=self.merger(hidden_states))
