import cv2
import numpy as np


class detectarCara:

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        _, self.frame = self.cap.read()

        cv2.namedWindow('Sistema de Acceso Facial')

        #detector de rostros Haar Cascade (incluido en OpenCV)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)

    def empezarDeteccion(self):
        print("[OK] Cámara activa. Presiona ESC para salir.")

        while True:
            ret, self.frame = self.cap.read()

            if not ret:
                print("Algo salió mal. \nNo se pudo leer el frame de la cámara.")
                break

            vis = self.frame.copy()

            #convertir a escala de grises (requerido por el detector Haar)
            gris = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

            #detectar rostros en el frame
            rostros = self.detector.detectMultiScale(
                gris,
                scaleFactor=1.1,   #escala de reducción en cada pasada
                minNeighbors=5,    #detecciones mínimas para confirmar un rostro
                minSize=(60, 60)   #tamaño mínimo del rostro en píxeles
            )

            #dibujar recuadro verde sobre cada rostro detectado
            for (x, y, w, h) in rostros:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 80), 2)
                cv2.putText(
                    vis, "Rostro detectado",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 80), 2
                )

            #contador de rostros en pantalla
            cv2.putText(
                vis, f"Rostros: {len(rostros)}  |  ESC para salir",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

            cv2.imshow('Sistema de Acceso Facial', vis)

            #esc para salir (igual que tu código original)
            if cv2.waitKey(5) == 27:
                print("Sistema detenido.")
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    detectarCara().start_detecting()
