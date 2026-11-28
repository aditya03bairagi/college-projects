# Import OpenCV for webcam access, image processing, and face/eye detection.
import cv2

# Import os for handling file and folder paths.
import os

# Import load_model to load the already trained Keras model.
from keras.models import load_model

# Import NumPy for numerical operations and image array manipulation.
import numpy as np

# Import pygame mixer to play the alarm sound.
from pygame import mixer

# Import time to measure the actual duration for which eyes remain closed.
import time


# ----------------------------- ALARM SETUP -----------------------------

# Initialize the pygame mixer so that sound can be played.
mixer.init()

# Load the alarm sound from the project folder.
alarm_sound = mixer.Sound("alarm.wav")


# ------------------------- HAAR CASCADE FILES --------------------------

# Load the Haar Cascade used to detect the driver's face.
face_detection = cv2.CascadeClassifier(
    "haar cascade files\\haarcascade_frontalface_alt.xml"
)

# Load the Haar Cascade used to detect the left eye.
left_eye_detection = cv2.CascadeClassifier(
    "haar cascade files\\haarcascade_lefteye_2splits.xml"
)

# Load the Haar Cascade used to detect the right eye.
right_eye_detection = cv2.CascadeClassifier(
    "haar cascade files\\haarcascade_righteye_2splits.xml"
)


# ----------------------------- LOAD MODEL ------------------------------

# Load the already trained Driver Drowsiness CNN model.
# compile=False is used because we only need the model for prediction.
model = load_model("models/custmodel.h5", compile=False)


# The model was trained with these two classes.
# Class 0 represents a closed eye.
# Class 1 represents an open eye.
labels = ["Closed", "Open"]


# ----------------------------- WEBCAM ---------------------------------

# Open the default webcam.
capture = cv2.VideoCapture(0)

# Check whether the webcam was opened successfully.
if not capture.isOpened():

    # Stop the program if the webcam cannot be accessed.
    raise IOError("Cannot open webcam")


# Select the font that will be used for displaying text on the video.
font = cv2.FONT_HERSHEY_COMPLEX_SMALL


# ----------------------- DROWSINESS SETTINGS --------------------------

# The driver must keep both eyes closed for 3 seconds to trigger the alarm.
# We use 2.5 seconds for testing; later you can change it to 10.
CLOSED_SECONDS = 2.5


# Store the time when both eyes first become closed.
closed_start_time = None


# Store the time when the alarm was last played.
last_alarm_time = 0


# Wait at least 3 seconds before playing the alarm again.
ALARM_INTERVAL = 3


# Get the current project folder path.
path = os.getcwd()


# ----------------------------- MAIN LOOP ------------------------------

# Keep reading frames from the webcam until the user presses Q.
while True:

    # Read one frame from the webcam.
    ret, frame = capture.read()

    # Check whether the frame was captured successfully.
    if not ret:

        # Stop the program if the webcam frame cannot be read.
        print("Cannot read frame from webcam.")

        # Exit the loop.
        break


    # Get the height and width of the current video frame.
    height, width = frame.shape[:2]


    # Convert the colored frame into grayscale.
    # Haar Cascade works better with grayscale images.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    # ------------------------- FACE DETECTION --------------------------

    # Detect faces in the grayscale image.
    faces = face_detection.detectMultiScale(
        gray,                 # Grayscale image used for detection.
        minNeighbors=5,       # Controls how many neighboring detections are required.
        scaleFactor=1.1,      # Controls the image scale used during detection.
        minSize=(25, 25)      # Minimum size of a detected face.
    )


    # Initially assume that both eyes are not confirmed as closed.
    both_eyes_closed = False


    # -------------------------- FACE PROCESSING -----------------------

    # Process each detected face.
    for (x, y, w, h) in faces:

        # Draw a rectangle around the detected face.
        cv2.rectangle(
            frame,                    # Image on which the rectangle is drawn.
            (x, y),                   # Top-left corner of the rectangle.
            (x + w, y + h),           # Bottom-right corner of the rectangle.
            (100, 100, 100),          # Rectangle color.
            1                         # Rectangle thickness.
        )


        # Extract the face region from the grayscale image.
        face_gray = gray[y:y+h, x:x+w]


        # Extract the face region from the original colored image.
        face_color = frame[y:y+h, x:x+w]


        # ----------------------- EYE DETECTION ------------------------

        # Detect the left eye inside the detected face.
        left_eye = left_eye_detection.detectMultiScale(
            face_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )


        # Detect the right eye inside the detected face.
        right_eye = right_eye_detection.detectMultiScale(
            face_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )


        # Initially no prediction is available for the left eye.
        left_prediction = None


        # Initially no prediction is available for the right eye.
        right_prediction = None


        # -------------------------- LEFT EYE ---------------------------

        # Process the first detected left-eye region.
        for (ex, ey, ew, eh) in left_eye[:1]:

            # Crop the left eye from the face image.
            eye = face_color[ey:ey+eh, ex:ex+ew]


            # Make sure the cropped eye image is not empty.
            if eye.size == 0:

                # Skip this eye if the image is empty.
                continue


            # Convert the eye image to grayscale.
            eye = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)


            # Resize the eye image to the same size used during training.
            eye = cv2.resize(eye, (24, 24))


            # Normalize pixel values from 0-255 to 0-1.
            eye = eye / 255.0


            # Reshape the image into the expected CNN input format.
            eye = eye.reshape(24, 24, 1)


            # Add the batch dimension because the model expects a batch of images.
            eye = np.expand_dims(eye, axis=0)


            # Ask the CNN model to predict the eye state.
            prediction = model.predict(eye, verbose=0)


            # The model has two Softmax outputs:
            # index 0 = Closed and index 1 = Open.
            # argmax selects the class with the highest probability.
            left_prediction = int(np.argmax(prediction, axis=1)[0])


            # Display the predicted eye state.
            left_label = "Open" if left_prediction == 1 else "Closed"

            # Green for Open and Red for Closed eye.
            left_color = (0, 255, 0) if left_prediction == 1 else (0, 0, 255)

            # Write the left-eye prediction on the video.
            cv2.putText(
                frame,
                "Left: " + left_label,
                (x + ex, y + ey - 5),
                font,
                0.7,
                left_color,
                1,
                cv2.LINE_AA
            )


            # Process only the first detected left eye.
            break


        # ------------------------- RIGHT EYE ---------------------------

        # Process the first detected right-eye region.
        for (ex, ey, ew, eh) in right_eye[:1]:

            # Crop the right eye from the face image.
            eye = face_color[ey:ey+eh, ex:ex+ew]


            # Make sure the cropped eye image is not empty.
            if eye.size == 0:

                # Skip this eye if the image is empty.
                continue


            # Convert the eye image to grayscale.
            eye = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)


            # Resize the eye image to 24x24 pixels.
            eye = cv2.resize(eye, (24, 24))


            # Normalize the pixel values between 0 and 1.
            eye = eye / 255.0


            # Reshape the image into the CNN input format.
            eye = eye.reshape(24, 24, 1)


            # Add the batch dimension.
            eye = np.expand_dims(eye, axis=0)


            # Get the prediction from the trained CNN.
            prediction = model.predict(eye, verbose=0)


            # Select the class with the highest Softmax probability.
            # 0 = Closed and 1 = Open.
            right_prediction = int(np.argmax(prediction, axis=1)[0])


            # Convert the numeric prediction into readable text.
            right_label = "Open" if right_prediction == 1 else "Closed"

            # Green for Open and Red for Closed.
            right_color = (0, 255, 0) if right_prediction == 1 else (0, 0, 255)

            # Display the right-eye prediction on the video.
            cv2.putText(
                frame,
                "Right: " + right_label,
                (x + ex, y + ey - 5),
                font,
                0.7,
                right_color,
                1,
                cv2.LINE_AA
            )


            # Process only the first detected right eye.
            break


        # ---------------------- CHECK BOTH EYES -----------------------

        # Continue only when both eyes have valid predictions.
        if left_prediction is not None and right_prediction is not None:

            # Drowsiness starts only when both eyes are predicted as closed.
            if left_prediction == 0 and right_prediction == 0:

                # Both eyes are currently closed.
                both_eyes_closed = True

            else:

                # At least one eye is open.
                both_eyes_closed = False


        # Process only the first detected face.
        break


    # ---------------------- DROWSINESS TIMER --------------------------

    # Get the current time in seconds.
    current_time = time.time()


    # Check whether both eyes are currently closed.
    if both_eyes_closed:

        # If this is the first closed-eye frame, save its starting time.
        if closed_start_time is None:

            # Start measuring the closed-eye duration.
            closed_start_time = current_time


        # Calculate how long both eyes have remained closed.
        closed_duration = current_time - closed_start_time


        # Display the current eye-closed duration.
        cv2.putText(
            frame,
            f"Eyes Closed: {closed_duration:.1f}s",
            (10, height - 20),
            font,
            1,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )


        # Check whether the closed-eye duration has reached the threshold.
        if closed_duration >= CLOSED_SECONDS:

            # Display a warning message.
            cv2.putText(
                frame,
                "WAKE UP!",
                (width // 2 - 100, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3
            )


            # Check whether enough time has passed since the last alarm.
            if current_time - last_alarm_time >= ALARM_INTERVAL:

                # Play the alarm sound.
                try:
                    alarm_sound.play()

                # Ignore any temporary audio error.
                except:
                    pass


                # Store the current time as the last alarm time.
                last_alarm_time = current_time


            # Draw a red border around the screen.
            cv2.rectangle(
                frame,
                (0, 0),
                (width, height),
                (0, 0, 255),
                4
            )


    else:

        # Reset the timer when the eyes are not continuously closed.
        closed_start_time = None


        # Display the active status.
        cv2.putText(
            frame,
            "Active",
            (10, height - 20),
            font,
            1,
            (0, 255, 0),  # Green Color
            2,            # Text thickness
            cv2.LINE_AA
        )


    # ------------------------- DISPLAY FRAME --------------------------

    # Show the processed webcam frame in a window.
    cv2.imshow("Driver Drowsiness Detection", frame)


    # Wait for a keyboard key.
    # Press Q to stop the program.
    if cv2.waitKey(1) & 0xFF == ord("q"):

        # Exit the while loop.
        break


# ----------------------------- CLEANUP -------------------------------

# Release the webcam.
capture.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

# Shut down the pygame audio system.
mixer.quit()
