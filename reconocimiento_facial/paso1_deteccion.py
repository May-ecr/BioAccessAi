"""
paso1_deteccion.py
Detección de rostros en tiempo real.
Basado en la clase ObjectTracker del usuario, adaptada para rostros.
Presiona ESC para salir.
"""

import cv2 #libreria que nos ayuda con los arreglos 
import numpy as np #libreria para usar la cámara y la visión artificial.


class FaceDetector: #esta clase encapsula todo el sistema 

    def __init__(self): #este seria el constructor de la clase
        self.cap = cv2.VideoCapture(0) #abrimos la webcam
        _, self.frame = self.cap.read()#y leemos el primer frame 

        cv2.namedWindow('Sistema de Acceso Facial') #creamos una ventana 

        # Detector de rostros Haar Cascade (incluido en OpenCV, sin instalación extra)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml" #aqui cargamos el detector de rostros haarCascade
        self.detector = cv2.CascadeClassifier(cascade_path)

    def start_detecting(self): #este es el método principal 
        print("[OK] Cámara activa. Presiona ESC para salir.")

        while True: #con este while creamos un loop infiinito para el video en tiempo real 
            ret, self.frame = self.cap.read() #ret es para indicar que la camara funciona bien

            if not ret:#aqui validamos que algo sale mal con la camara o el video envien un mensaje, asi no truena el codigo
                print("[ERROR] No se pudo leer el frame de la cámara.")
                break

            vis = self.frame.copy() #copia para dinujar 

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
