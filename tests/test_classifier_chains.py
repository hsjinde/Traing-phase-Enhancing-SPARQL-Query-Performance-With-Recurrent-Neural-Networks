"""Classifier Chains 模型結構測試（需要 tensorflow 與 transformers，沒有就略過）。"""
import unittest

try:
    import tensorflow  # noqa: F401
    import transformers  # noqa: F401
    HAS_TF = True
except ImportError:  # pragma: no cover - 依環境而定
    HAS_TF = False


@unittest.skipUnless(HAS_TF, "需要 tensorflow 與 transformers")
class BertClassifierChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import Classifier_Chains as cc
        from transformers import BertConfig, TFBertModel

        # 用很小的 BERT 設定，避免下載 bert-base-cased
        tiny = BertConfig(vocab_size=100, hidden_size=8, num_hidden_layers=1,
                          num_attention_heads=2, intermediate_size=16)

        class _TinyAuto:
            @staticmethod
            def from_pretrained(name):
                return TFBertModel(tiny)

        module = cc._MODULE
        cls._original = module.TFAutoModel
        module.TFAutoModel = _TinyAuto
        cls.cc = cc

    @classmethod
    def tearDownClass(cls):
        cls.cc._MODULE.TFAutoModel = cls._original

    def input_names(self, model):
        return [tensor.name.split(":")[0] for tensor in model.inputs]

    def test_chain_member_receives_previous_labels(self):
        model = self.cc.BertClassifierChainModel.build_model(4, maxlen=6, Number_label=3)

        self.assertIn("previous_labels", self.input_names(model))
        self.assertEqual(tuple(model.get_layer("previous_labels").output.shape), (None, 3))

    def test_first_member_has_no_previous_labels(self):
        model = self.cc.BertClassifierChainModel.build_model(4, maxlen=6)

        self.assertNotIn("previous_labels", self.input_names(model))

    def test_previous_labels_change_the_prediction(self):
        import numpy as np

        model = self.cc.BertClassifierChainModel.build_model(4, maxlen=6, Number_label=2)
        ids = np.ones((1, 6), dtype="int32")
        mask = np.ones((1, 6), dtype="int32")
        a = model.predict([np.array([[0.0, 0.0]]), ids, mask], verbose=0)
        b = model.predict([np.array([[1.0, 1.0]]), ids, mask], verbose=0)
        self.assertFalse(np.allclose(a, b))


if __name__ == "__main__":
    unittest.main()
