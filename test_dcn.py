from ultralytics import YOLO
import torch

print("=== 1. 开始加载自定义 DCN 模型 ===")
# 实例化模型（如果 YAML 里的 C2f_DCN 没注册好，这里会报错）
yaml_path = 'yolov8n-dcn.yaml'
model = YOLO(yaml_path)

print("\n=== 2. 检查网络结构 ===")
# 打印详细的网络结构，你可以往上翻看看有没有 C2f_DCN
model.info(detailed=True)

print("\n=== 3. 终极测试：前向传播 (Forward Pass) ===")
# 伪造一张全黑的图片 (Batch=1, Channels=3, H=640, W=640)
dummy_img = torch.zeros(1, 3, 640, 640)

try:
    # 提取底层的 PyTorch 原生模型并传入假图片
    pytorch_model = model.model
    # 开启 eval 模式进行测试
    pytorch_model.eval()

    with torch.no_grad():
        output = pytorch_model(dummy_img)

    print("\n🎉 恭喜！模型前向传播测试完美通过！")
    print("DCNv2 模块的输入输出维度匹配，底层改造彻底成功！")

except Exception as e:
    print("\n❌ 运行出错，请检查下方的报错信息：")
    print(e)