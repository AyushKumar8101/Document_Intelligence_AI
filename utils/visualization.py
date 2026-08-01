from PIL import ImageDraw, ImageFont


def draw_predictions(image, boxes, predicted_labels):

    vis_image = image.copy()
    draw = ImageDraw.Draw(vis_image)

    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except:
        font = ImageFont.load_default()

    color_map = {
        "question": "blue",
        "answer": "green",
        "header": "red",
        "other": "orange"
    }

    for box, label in zip(boxes, predicted_labels):

        x1, y1, x2, y2 = box

        color = color_map.get(label, "black")

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=2
        )

        bbox = draw.textbbox(
            (0, 0),
            label,
            font=font
        )

        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        ty = max(0, y1 - th - 2)

        draw.rectangle(
            [x1, ty, x1 + tw + 4, ty + th + 2],
            fill=color
        )

        draw.text(
            (x1 + 2, ty + 1),
            label,
            fill="white",
            font=font
        )

    return vis_image