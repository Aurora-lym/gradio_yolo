import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
import os

# 加载模型
model = YOLO("yolo11n.pt")


def img_workflow(img, conf, iou):
    # 如果图像为空，返回原图
    if img is None:
        return img

    # 使用YOLO模型进行预测
    results = model(img, conf=conf, iou=iou)

    # 获取带检测框的图像（numpy格式）
    result_img = results[0].plot()

    # 返回处理后的图像
    return result_img


def video_workflow(video_path, conf, iou):
    # 如果视频路径为空，返回 None
    if not video_path:
        return None

    # 使用YOLO模型进行视频预测
    # save=True 会自动保存结果视频到 runs/detect/predict*/
    results = model.predict(
        source=video_path,
        conf=conf,
        iou=iou,
        save=True,
        project="runs/detect",  # 指定保存目录
        name="predict"  # 指定保存名称
    )

    # 获取保存的输出视频路径
    save_dir = results[0].save_dir  # 获取保存目录路径

    # 获取原始视频文件名
    video_name = os.path.basename(video_path)

    # 构造输出视频路径（YOLO保存的视频文件名与输入相同）
    output_path = os.path.join(save_dir, video_name)

    # 返回输出视频路径
    return output_path


with gr.Blocks() as demo2:
    gr.Markdown("## YOLO11 目标检测演示")

    with gr.Tabs():
        with gr.TabItem("图片检测"):
            with gr.Row():
                inp_img = gr.Image(type="numpy", label="上传图像")
                out_img = gr.Image(type="numpy", label="输出图像")

            with gr.Row():
                conf1 = gr.Slider(0, 1, value=0.25, label="置信度阈值 (conf)")
                iou1 = gr.Slider(0, 1, value=0.45, label="IOU阈值 (iou)")
                btn1 = gr.Button("运行检测", variant="primary")
                btn1.click(img_workflow, [inp_img, conf1, iou1], out_img)

        with gr.TabItem("视频检测"):
            with gr.Row():
                inp_vid = gr.Video(label="上传视频")  # 默认返回文件路径
                out_vid = gr.Video(label="输出视频")

            with gr.Row():
                conf2 = gr.Slider(0, 1, value=0.25, label="置信度阈值 (conf)")
                iou2 = gr.Slider(0, 1, value=0.45, label="IOU阈值 (iou)")
                btn2 = gr.Button("运行检测", variant="primary")
                btn2.click(video_workflow, [inp_vid, conf2, iou2], out_vid)

        with gr.TabItem("使用说明"):
            gr.Markdown("""
            - **图片检测**：上传图片后点击运行，实时显示检测结果
            - **视频检测**：上传视频后点击运行，处理完成后会显示输出视频（处理时间取决于视频长度）
            - **参数说明**：
                - `conf`：置信度阈值，越高则检测越严格
                - `iou`：非极大值抑制阈值，用于去除重叠框
            - 视频结果会自动保存在 `runs/detect/predict*/` 目录下
            """)

demo2.launch(share=True)