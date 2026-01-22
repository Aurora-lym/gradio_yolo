import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np

# 在全局加载模型（避免每次点击都重新加载）
model = YOLO("yolo11n.pt")


def detect(img, conf, iou):
    # 如果图像为空，返回原图
    if img is None:
        return img

    # 使用YOLO模型进行预测
    # img是numpy数组格式，可以直接传给YOLO
    results = model(img, conf=conf, iou=iou)

    # 获取带检测框的图像（numpy格式）
    result_img = results[0].plot()

    # 返回处理后的图像
    return result_img


# 使用gradio有多种方式，常用的：Blocks、Interface
# Blocks即为主界面
with gr.Blocks(title="Gradio Demo") as demo:
    gr.Markdown("# 图像处理")  # 使用Markdown方法直接输入文字
    gr.Markdown("# 上传你的图片进行处理")

    # 行组件与列组件
    with gr.Row():
        with gr.Column():
            # image/Slider/Button
            inp = gr.Image(type="numpy", label="输入图像")  # type为数据类型，Label是窗口名
            conf = gr.Slider(0.0, 1.0, value=0.25, label="conf")  # Slider是一个滑块，用来调整参数
            iou = gr.Slider(0.0, 1.0, value=0.70, label="iou")  # 里面的四个参数为最小值、最大值、默认值以及窗口名
            btn = gr.Button("点击运行")  # 可以触发事件

        with gr.Column():
            out = gr.Image(type="numpy", label="输出图像")

    btn.click(fn=detect, inputs=[inp, conf, iou], outputs=[out])  # 绑定事件，点击按键会触发fn函数，inputs为函数输入，outputs为函数输出

demo.launch(share=True)