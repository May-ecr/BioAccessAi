"""
paso1_deteccion.py
Detección de rostros en tiempo real.
Basado en la clase ObjectTracker del usuario, adaptada para rostros.
Presiona ESC para salir.
"""

import cv2
import numpy as np


class FaceDetector:

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        _, self.frame = self.cap.read()

        cv2.namedWindow('Sistema de Acceso Facial')

        # Detector de rostros Haar Cascade (incluido en OpenCV, sin instalación extra)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)

    def start_detecting(self):
        print("[OK] Cámara activa. Presiona ESC para salir.")

        while True:
            ret, self.frame = self.cap.read()

            if not ret:
                print("[ERROR] No se pudo leer el frame de la cámara.")
                break

            vis = self.frame.copy()

            # Convertir a escala de grises (requerido por el detector Haar)
            gris = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

            # Detectar rostros en el frame
            rostros = self.detector.detectMultiScale(
                gris,
                scaleFactor=1.1,   # Escala de reducción en cada pasada
                minNeighbors=5,    # Detecciones mínimas para confirmar un rostro
                minSize=(60, 60)   # Tamaño mínimo del rostro en píxeles
            )

            # Dibujar recuadro verde sobre cada rostro detectado
            for (x, y, w, h) in rostros:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 80), 2)
                cv2.putText(
                    vis, "Rostro detectado",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 80), 2
                )

            # Contador de rostros en pantalla
            cv2.putText(
                vis, f"Rostros: {len(rostros)}  |  ESC para salir",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

            cv2.imshow('Sistema de Acceso Facial', vis)

            # ESC para salir (igual que tu código original)
            if cv2.waitKey(5) == 27:
                print("[INFO] Sistema detenido.")
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    FaceDetector().start_detecting()
