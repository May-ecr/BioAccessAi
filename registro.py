"""
paso2_registro.py
Registro de usuarios con foto existente.
Guarda los datos en empl
oyees.json y verifica que el rostro sea detectable.
"""

import cv2
import json
from pathlib import Path
from PIL import Image
import numpy as np


# Archivos de datos
BASE_DIR = Path(__file__).resolve().parent #esta ruta
JSON_PATH = BASE_DIR / "employees.json"#y esta sirve para guardar la infromacion del json en la msima carpeta 
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(CASCADE_PATH) #y aqui creamos el detector 


# ── Carga y guardado ─────────────────────────────────────────────────────────

def cargar_usuarios() -> list: #funcion para cargar usuarios, si hay los lee y si no la lista se carga como vacia 
    """Carga la lista de usuarios desde el JSON, o retorna lista vacía."""
    if JSON_PATH.exists():
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("employees", [])
    return []


def guardar_usuarios(usuarios: list) -> None: #da el formato del json 
    """Guarda la lista de usuarios en el JSON."""
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({"employees": usuarios}, f, ensure_ascii=False, indent=2)


def generar_id(usuarios: list) -> str:#genera los ids para cada usuario 
    """Genera un ID único correlativo."""
    if not usuarios:
        return "USR-001"
    ultimo = max(int(u["id"].split("-")[1]) for u in usuarios)
    return f"USR-{ultimo + 1:03d}"

####verificamos el rostro 
def verificar_rostro(ruta_imagen: str) -> bool:
    """Verifica que la imagen contenga al menos un rostro detectable."""
    img = Image.open(ruta_imagen).convert("L") #convertimos la imagen capturada a grises 
    arr = np.array(img, dtype=np.uint8)
    rostros = detector.detectMultiScale(arr, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return len(rostros) > 0#retorna el rostro que aparece solo si si se detecta un rostro, sino no hay infromacion que retornar 


def mostrar_preview(ruta_imagen: str, nombre: str) -> None:
    """Muestra una ventana con la foto registrada."""
    img = cv2.imread(ruta_imagen)
    if img is None:
        return

    h, w = img.shape[:2]
    if w > 400:
        escala = 400 / w
        img = cv2.resize(img, (400, int(h * escala)))

    cv2.putText(img, nombre, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 80), 2)
    cv2.putText(img, "Presiona cualquier tecla para continuar", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.imshow("Preview - Usuario registrado", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Registro principal ───────────────────────────────────────────────────────

def registrar_usuario() -> None:

    separador = "=" * 50
    print(f"\n{separador}")
    print("  REGISTRO DE NUEVO USUARIO")
    print(f"{separador}\n")

    # Cargar usuarios existentes
    usuarios = cargar_usuarios()
    nuevo_id = generar_id(usuarios)
    print(f"  ID asignado automáticamente: {nuevo_id}\n")

    # Datos
    nombre = input("  Nombre completo    : ").strip()
    if not nombre:
        print("[ERROR] El nombre no puede estar vacío.")
        return

    edad_str = input("  Edad               : ").strip()
    try:
        edad = int(edad_str)
    except ValueError:
        print("[ERROR] La edad debe ser un número.")
        return

    carrera = input("  Carrera            : ").strip()
    departamento = input("  Departamento       : ").strip()

    # Imagen
    print("\nIngresa la ruta de la carpeta con imágenes del usuario")
    carpeta = input("Carpeta: ").strip().strip('"')
   # ruta = input("  Ruta de la imagen  : ").strip().strip('"')
    carpeta_path = Path(carpeta)

    if not Path(carpeta).exists():
        print("[ERROR] La carpeta no existe")
        return

    # print("\n  Verificando rostro en la imagen...")
    # if not verificar_rostro(ruta):
    #     print("[ERROR] No se detectó ningún rostro en la imagen.")
    #     print("  Usa una foto donde tu cara sea visible y bien iluminada.")
    #     return

    imagenes_validas = []

    print("\n  Verificando imágenes en la carpeta...")

    for ruta in carpeta_path.glob("*"):

        if ruta.suffix.lower() not in [".jpg", ".png", ".jpeg"]:
            continue

        if not verificar_rostro(str(ruta)):
            print(f"  [ERROR] No se detectó rostro en: {ruta.name}")
            continue

        print(f"  [OK] Rostro detectado en: {ruta.name}")
        imagenes_validas.append(ruta)

    if not imagenes_validas:
        print("\n[ERROR] No hay imágenes válidas en la carpeta.")
        return

    print(f"\n  Total de imágenes válidas: {len(imagenes_validas)}")

    print("  [OK] Rostro detectado correctamente.")

    # Crear usuario
    nuevo_usuario = {
        "id": nuevo_id,
        "nombre": nombre,
        "edad": edad,
        "carrera": carrera,
        "departamento": departamento,
        "carpeta": carpeta
    }


    # Guardar
    usuarios.append(nuevo_usuario)
    guardar_usuarios(usuarios)

    # Confirmación
    print(f"\n{separador}")
    print("  USUARIO REGISTRADO EXITOSAMENTE")
    print(separador)
    print(f"  ID          : {nuevo_id}")
    print(f"  Nombre      : {nombre}")
    print(f"  Edad        : {edad} años")
    print(f"  Carrera     : {carrera}")
    print(f"  Departamento: {departamento}")
    print(f"  Imagen      : {carpeta}")
    print(f"  Total en sistema: {len(usuarios)} usuario(s)")
    print(f"{separador}\n")


if __name__ == "__main__":
    registrar_usuario()
