import easyocr
import cv2
import time
import json

reader = easyocr.Reader(['en'], gpu=False)


def run_ocr(image):

    start = time.time()

    results = reader.readtext(image)

    end = time.time()

    inference_time = end - start

    output = []

    for bbox, text, conf in results:

        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))

        cv2.rectangle(
            image,
            top_left,
            bottom_right,
            (0,255,0),
            2
        )

        cv2.putText(
            image,
            text,
            top_left,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0),
            2
        )

        output.append({

            "text": text,

            "bbox": [[int(point[0]), int(point[1])] for point in bbox],

            "confidence": float(conf)

        })


    return image, output, inference_time