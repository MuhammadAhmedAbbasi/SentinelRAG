import os
from funasr import AutoModel

class OfflineAudioTranscription:
    def __init__(self, prent_dir_name:str = "downloaded_models", model_name: str = "paraformer-zh"):
        path = os.path.join(os.getcwd(), prent_dir_name)
        model_path = os.path.abspath(os.path.join(path, model_name))
        self.model = self._initialize(model_path)
    def _initialize(self, model_path):
        model = AutoModel(model = model_path, model_revision = "v2.0.4",
                  vad_model = "fsmn-vad", vad_model_revision = "v2.0.4",
                  punc_model = "ct-punc-c", punc_model_revision = "v2.0.4",
                  )
        return model
    def transcribe(self, audio: bytes):
        res = self.model.generate(input=audio, batch_size_s=300, language="en", cache={})
        res = res[-1]['text']
        return res

