from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxconverter_common import float16
import onnx
import onnxruntime

print("ONNX 版本:", onnx.__version__)          # 需 >=1.14.0
print("ONNX Runtime 版本:", onnxruntime.__version__)  # 需 >=1.15.0
# from onnxruntime.quantization import quantize_dynamic, QuantType

# 输入和输出模型路径
input_model = "runs/obb-r18-1000/train/rtdetr-r18-ContextGuided-AADA-rotate-obb/weights/fp32.onnx"
output_model = "runs/obb-r18-1000/train/rtdetr-r18-ContextGuided-AADA-rotate-obb/weights/int8-dynamic.onnx"

# 执行动态量化
quantize_dynamic(
    input_model, 
    output_model,
    weight_type=QuantType.QInt8  # 权重量化为Int8
)

# # 加载原始模型
# model = onnx.load(input_model)

# # 转换为FP16
# model_fp16 = float16.convert_float_to_float16(model)

# # 保存新模型
# onnx.save(model_fp16, output_model)