
import cv2
import mediapipe as mp


class HandDetector:

    def __init__(
        self,
        max_hands=2,
        detection_confidence=0.7,
        tracking_confidence=0.7
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

    def find_hands(self, image, draw=True):
        rgb_image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        self.results = self.hands.process(rgb_image)

        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    image,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

        return image

    def find_positions(self, image, hand_number=0):
        positions = []

        if self.results.multi_hand_landmarks:
            if hand_number < len(self.results.multi_hand_landmarks):

                hand = self.results.multi_hand_landmarks[hand_number]

                height, width, _ = image.shape

                for landmark_id, landmark in enumerate(hand.landmark):
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    positions.append([landmark_id, x, y])

        return positions

    def close(self):
        self.hands.close()
