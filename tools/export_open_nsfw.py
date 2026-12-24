#!/usr/bin/env python3

# export the open nsfw model used by roop.predictor to onnx
import sys
import numpy
import onnxruntime
import opennsfw2
import tensorflow
import tf2onnx

if __name__ == '__main__':
    output_path = sys.argv[1]
    model = opennsfw2.make_open_nsfw_model()
    signature = [tensorflow.TensorSpec((1, 224, 224, 3), tensorflow.float32, name='input')]
    tf2onnx.convert.from_keras(model, input_signature=signature, opset=13, output_path=output_path)
    # validate export
    session = onnxruntime.InferenceSession(output_path, providers=['CPUExecutionProvider'])
    for seed in range(5):
        image = numpy.random.default_rng(seed).uniform(-120, 150, (1, 224, 224, 3)).astype(numpy.float32)
        difference = numpy.abs(model(image).numpy() - session.run(None, {'input': image})[0]).max()
        print('max difference', difference)
        assert difference < 1e-4
