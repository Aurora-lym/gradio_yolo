import gradio as gr


def detect(img, conf, iou):
    pass  # 构造占位函数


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