# SPDX-License-Identifier: Apache-2.0
"""Top-level Mistral Large 5 VLM/LLM Model class for oMLX."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import InputEmbeddingsFeatures

from .config import ModelConfig
from .language import LanguageModel
from .vision import MistralLarge5MultiModalProjector, build_vision_tower


class Model(nn.Module):
    """Mistral Large 5 multimodal (Pixtral + hybrid GDP/DSA MoE) model."""

    bf16_only_prefixes = ("vision_tower.", "multi_modal_projector.")

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        if config.vision_config is not None:
            self.vision_tower: nn.Module | None = build_vision_tower(
                config.vision_config
            )
            self.multi_modal_projector: MistralLarge5MultiModalProjector | None = (
                MistralLarge5MultiModalProjector(config)
            )
        else:
            self.vision_tower = None
            self.multi_modal_projector = None

    @staticmethod
    def _merge_image_features(
        image_token_index: int,
        image_features: mx.array,
        inputs_embeds: mx.array,
        input_ids: mx.array,
    ) -> mx.array:
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        image_features = image_features.astype(inputs_embeds.dtype)

        batch_size, seq_len = input_ids.shape
        outputs = []
        feat_offset = 0
        for b in range(batch_size):
            ids_b = input_ids[b]
            emb_b = inputs_embeds[b]
            mask_b = ids_b == image_token_index
            positions = mx.where(mask_b, mx.arange(seq_len, dtype=mx.int32), -1)
            pos_list = [int(p) for p in positions.tolist() if p >= 0]
            n_img = len(pos_list)
            if n_img == 0:
                outputs.append(emb_b)
                continue
            feats_b = image_features[feat_offset : feat_offset + n_img]
            feat_offset += n_img
            idx_arr = mx.array(pos_list, dtype=mx.int32)
            emb_b = emb_b.at[idx_arr].add(feats_b - emb_b[idx_arr])
            outputs.append(emb_b)
        return mx.stack(outputs, axis=0)

    def image_feature_grids(self, image_sizes: Any) -> list[tuple[int, int]]:
        """``(rows, cols)`` of each image's projected features, one ``[IMG]`` each."""
        assert self.multi_modal_projector is not None
        m = self.config.spatial_merge_size
        grids = self.multi_modal_projector.patch_merger.grid_sizes(image_sizes)
        return [(h // m, w // m) for h, w in grids]

    def image_feature_rows(self, image_sizes: Any) -> list[int]:
        """Number of projected feature rows (``[IMG]`` tokens) of each image."""
        return [rows * cols for rows, cols in self.image_feature_grids(image_sizes)]

    def image_token_ids(self, image_size: Any) -> list[int]:
        """The tokens the processor expands one image into.

        Rows of ``[IMG]`` separated by ``[IMG_BREAK]``, closed by ``[IMG_END]``.
        """
        ((rows, cols),) = self.image_feature_grids([image_size])
        ids: list[int] = []
        for row in range(rows):
            ids.extend([self.config.image_token_index] * cols)
            ids.append(
                self.config.image_break_token_id
                if row < rows - 1
                else self.config.image_end_token_id
            )
        return ids

    def image_token_starts(self, token_ids: list[int], image_sizes: Any) -> list[int]:
        """Position of each image's first ``[IMG]`` token in ``token_ids``."""
        image_id = self.config.image_token_index
        end_id = self.config.image_end_token_id
        starts: list[int] = []
        counts: list[int] = []
        count = 0
        for i, token in enumerate(token_ids):
            if token == image_id:
                if count == 0:
                    starts.append(i)
                count += 1
            elif token == end_id and count:
                counts.append(count)
                count = 0
        if count or counts != self.image_feature_rows(image_sizes):
            raise ValueError("Image tokens do not match the image sizes")
        return starts

    def encode_images(
        self, pixel_values: mx.array | list[Any], image_sizes: Any = None
    ) -> list[mx.array]:
        """Projected features of each image, each image encoded on its own.

        Pixtral attends only within an image, so an image's features do not
        depend on the other images and the cost stays linear in their number.
        """
        assert self.vision_tower is not None and self.multi_modal_projector is not None
        if not isinstance(pixel_values, list):
            if pixel_values.ndim == 3:
                pixel_values = pixel_values[None, ...]
            pixel_values = [pixel_values[i] for i in range(pixel_values.shape[0])]
        images = [mx.array(pv).reshape(-1, *pv.shape[-3:])[0] for pv in pixel_values]
        if image_sizes is None:
            image_sizes = [pv.shape[-2:] for pv in images]
        patch = self.multi_modal_projector.patch_merger.patch_size
        grids = self.multi_modal_projector.patch_merger.grid_sizes(image_sizes)

        features = []
        for pv, (rows, cols) in zip(images, grids, strict=True):
            size = [(rows * patch, cols * patch)]
            # The processor pads each image to the largest in the request.
            pv = pv[None, :, : rows * patch, : cols * patch]
            hidden, _ = self.vision_tower(pv.transpose(0, 2, 3, 1), image_sizes=size)
            features.append(self.multi_modal_projector(hidden.squeeze(0), size))
            mx.eval(features[-1])
        return features

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | None = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        assert input_ids is not None
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if pixel_values is None or self.vision_tower is None or self.multi_modal_projector is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        image_features = kwargs.get("cached_image_features")
        if image_features is None:
            image_features = mx.concatenate(
                self.encode_images(pixel_values, kwargs.get("image_sizes")), axis=0
            )

        merged = self._merge_image_features(
            self.config.image_token_index,
            image_features,
            inputs_embeds,
            input_ids,
        )
        return InputEmbeddingsFeatures(inputs_embeds=merged)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | None = None,
        cache: list[Any] | None = None,
        **kwargs: Any,
    ):
        emb = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            inputs=None,
            inputs_embeds=emb.inputs_embeds,
            cache=cache,
            skip_logits=kwargs.get("skip_logits", False),
            return_hidden=kwargs.get("return_hidden", False),
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        cleaned: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.endswith((".qscale_weight", ".qscale_act")):
                continue
            if k.startswith("language_model.mtp.") and "mtp" not in self.language_model:
                continue
            if k == "vision_tower.patch_conv.weight" and v.ndim == 4 and v.shape[1] == 3 and v.shape[-1] != 3:
                v = v.transpose(0, 2, 3, 1)
            cleaned[k] = v
        return cleaned
