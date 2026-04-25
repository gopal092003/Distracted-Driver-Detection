import cv2
import numpy as np

from src.data.preprocessing import get_preprocessing_function


def run_realtime_inference(model, config, class_indices):
    """
    Real-time webcam inference
    Press 'q' to quit
    """

    model_name = config["model"]["name"]
    image_size = config["model"]["input"]["image_size"]

    preprocessing_fn = get_preprocessing_function(model_name)

    idx_to_class = {v: k for k, v in class_indices.items()}

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.resize(frame, (image_size, image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype("float32")

        if preprocessing_fn:
            img = preprocessing_fn(img)
        else:
            img = img / 255.0

        img = np.expand_dims(img, axis=0)

        preds = model.predict(img, verbose=0)
        class_id = np.argmax(preds)
        confidence = float(np.max(preds))

        label = idx_to_class[class_id]

        # Display
        text = f"{label} ({confidence:.2f})"
        cv2.putText(
            frame,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Driver Behavior Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()