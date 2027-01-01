语音合成（TTS）
================

文本转语音（Text-to-Speech，TTS）要决定一段文字怎样发音、每个音持续多久，以及如何把这些信息合成为波形。
初次阅读可从路线图开始。想了解一个完整系统，可以沿着 ``文本 → 音素 → 梅尔频谱 → 波形`` 依次阅读
:doc:`TTS前处理` 、:doc:`FastSpeech <FastSpeech 完整介绍>` 和 :doc:`HiFi-GAN <HiFi-GAN完整介绍>` 。

.. toctree::
   :maxdepth: 1
   :caption: 入门
   :name: TTS

   语音合成模型发展路线图
   TTS前处理

.. toctree::
   :maxdepth: 1
   :caption: 经典声学模型

   Tacotron <Tacotron完整介绍>
   FastSpeech <FastSpeech 完整介绍>

.. toctree::
   :maxdepth: 1
   :caption: 神经声码器

   WaveNet <WaveNet完整介绍>
   WaveGlow <WaveGlow完整介绍>
   MelGAN <MelGAN完整介绍>
   HiFi-GAN <HiFi-GAN完整介绍>
   BigVGAN <BigVGAN完整介绍>

.. toctree::
   :maxdepth: 1
   :caption: 流匹配与生成模型

   Flow Matching <Flow Matching完整介绍>
   DiT <DiT完整介绍>
   F5-TTS <F5-TTS完整介绍>

.. toctree::
   :maxdepth: 1
   :caption: 离散语音表示与合成系统

   VALL-E <VALL-E完整介绍>
   CosyVoice <CosyVoice完整介绍>
   Spark-TTS <Spark-TTS完整介绍>
   Qwen-TTS <Qwen-TTS完整介绍>
   OmniVoice <OmniVoice完整介绍>
