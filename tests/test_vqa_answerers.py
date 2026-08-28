import sys
from types import ModuleType, SimpleNamespace

import torch
from PIL import Image

from src.retrieval.vqa.pipeline import Qwen2VLAnswerer


class _FakeInputs(dict):
    def to(self, device):
        self.device = device
        return self


class _FakeProcessor:
    last_messages = None

    @classmethod
    def from_pretrained(cls, model_name):
        cls.model_name = model_name
        return cls()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        type(self).last_messages = messages
        assert tokenize is False
        assert add_generation_prompt is True
        return "formatted prompt"

    def __call__(self, **kwargs):
        assert kwargs["text"] == ["formatted prompt"]
        assert kwargs["images"][0].mode == "RGB"
        return _FakeInputs(input_ids=torch.tensor([[1, 2, 3]]))

    def batch_decode(self, generated_ids, **kwargs):
        assert generated_ids[0].tolist() == [4, 5]
        return ["  Xã Cam Hải Đông  "]


class _FakeModel:
    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        cls.model_name = model_name
        cls.load_kwargs = kwargs
        return cls()

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        first_scores = torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 0.0]])
        second_scores = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 2.0]])
        return SimpleNamespace(
            sequences=torch.tensor([[1, 2, 3, 4, 5]]),
            scores=[first_scores, second_scores],
        )


def test_qwen2_vl_answerer_formats_image_question_and_decodes_answer(tmp_path, monkeypatch):
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProcessor
    fake_transformers.Qwen2VLForConditionalGeneration = _FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (8, 8), "white").save(image_path)

    answerer = Qwen2VLAnswerer("Qwen/test-model", device="cpu", max_new_tokens=12)
    answer, confidence = answerer.answer(str(image_path), "Xã này tên là gì?")

    assert answer == "Xã Cam Hải Đông"
    assert 0.0 < confidence < 1.0
    assert _FakeProcessor.model_name == "Qwen/test-model"
    assert _FakeModel.model_name == "Qwen/test-model"
    assert _FakeModel.load_kwargs["torch_dtype"] == torch.float32
    assert _FakeProcessor.last_messages[1]["content"][1]["text"] == "Xã này tên là gì?"
