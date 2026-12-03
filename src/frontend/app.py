
import streamlit as st
import requests
import pandas as pd
from reportlab.platypus import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.units import cm
from io import BytesIO
from datetime import datetime


def generar_informe_pdf(result, nombre_imagen):
    """
    Genera un informe PDF con los resultados del análisis.
    """

    buffer = BytesIO()

    documento = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    estilos = getSampleStyleSheet()

    titulo = ParagraphStyle(
        "TituloDermatologIA",
        parent=estilos["Title"],
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        fontSize=22,
        spaceAfter=12
    )

    subtitulo = ParagraphStyle(
        "SubtituloDermatologIA",
        parent=estilos["Normal"],
        textColor=colors.HexColor("#40546A"),
        alignment=TA_CENTER,
        fontSize=10,
        spaceAfter=20
    )

    contenido = []

    # Cabecera
    contenido.append(Paragraph("DERMATOLOGIA", titulo))
    contenido.append(
        Paragraph(
            "Informe de clasificación dermatológica mediante IA",
            subtitulo
        )
    )

    contenido.append(Paragraph(
        f"<b>Fecha del análisis:</b> {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        estilos["Normal"]
    ))

    contenido.append(Paragraph(
        f"<b>Imagen analizada:</b> {nombre_imagen}",
        estilos["Normal"]
    ))

    
    contenido.append(Spacer(1, 15))

    # Imagen analizada
    contenido.append(Paragraph(
        "Imagen analizada",
        estilos["Heading2"]
    ))

    imagen_bytes = st.session_state.get("imagen_analizada")

    if imagen_bytes:

        imagen_pdf = Image(
            BytesIO(imagen_bytes),
            width=7 * cm,
            height=7 * cm
        )

        imagen_pdf.hAlign = "CENTER"

        contenido.append(imagen_pdf)
        contenido.append(Spacer(1, 15))

    # Resultado principal
    contenido.append(Paragraph(
        "Resultado de la clasificación",
        estilos["Heading2"]
    ))


    categoria_original = result["predicted_class"]
    categoria = traducir_categoria(categoria_original)
    confianza = result["confidence"]

    datos_resultado = [
        ["Modelo utilizado", "VGG16"],
        ["Categoría predicha", categoria],
        ["Puntuación del modelo", f"{confianza * 100:.2f}%"]
    ]

    tabla_resultado = Table(
        datos_resultado,
        colWidths=[6 * cm, 10 * cm]
    )

    tabla_resultado.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#DCEEF4")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#17365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE6EF")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    contenido.append(tabla_resultado)
    contenido.append(Spacer(1, 20))

    # Distribución de puntuaciones
    contenido.append(Paragraph(
        "Distribución por categorías",
        estilos["Heading2"]
    ))

    puntuaciones = result["probabilities"]

    datos_puntuaciones = [
        ["Categoría", "Puntuación (%)"]
    ]

    for nombre, valor in puntuaciones.items():
        datos_puntuaciones.append([
            traducir_categoria(nombre),
            f"{valor * 100:.2f}%"
        ])

    tabla_puntuaciones = Table(
        datos_puntuaciones,
        colWidths=[10 * cm, 6 * cm]
    )

    tabla_puntuaciones.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE6EF")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#40546A"))
    ]))

    contenido.append(tabla_puntuaciones)
    contenido.append(Spacer(1, 20))

    # Recomendaciones
    contenido.append(Paragraph(
        "Información y recomendaciones",
        estilos["Heading2"]
    ))

    umbral = 0.75

    if confianza < umbral:

        contenido.append(Paragraph(
            estilos["Normal"]
        ))

    else:

        recomendaciones = {
            "1. Enfeksiyonel": [
                "Solicitar una valoración dermatológica para identificar "
                "el posible origen de la alteración.",
                "Mantener la zona limpia y evitar manipular las lesiones.",
                "No utilizar medicamentos por iniciativa propia."
            ],
            "2. Ekzama": [
                "Consultar con un dermatólogo para valorar la posible causa.",
                "Utilizar productos de higiene suaves.",
                "Evitar rascarse y observar posibles factores irritantes."
            ],
            "3. Akne": [
                "Mantener una rutina de higiene facial suave.",
                "Evitar manipular las lesiones.",
                "Consultar si persisten, empeoran o dejan cicatrices."
            ],
            "4. Pigment": [
                "Utilizar protección solar de amplio espectro.",
                "Observar posibles cambios en tamaño, forma o color.",
                "Consultar si la alteración es nueva o presenta cambios."
            ],
            "5. Benign": [
                "La clasificación automática no confirma que la lesión "
                "sea benigna.",
                "Observar posibles cambios en tamaño, forma o color.",
                "Consultar si aparecen cambios, sangrado o picor persistente."
            ],
            "6. Malign": [
                "Solicitar una valoración dermatológica preferente.",
                "La predicción no confirma malignidad.",
                "El profesional determinará si son necesarias pruebas adicionales."
            ]
        }

        lista = recomendaciones.get(categoria_original, [
            "Consultar con un profesional sanitario para valorar la lesión."
        ])

        for recomendacion in lista:
            contenido.append(
                Paragraph(f"- {recomendacion}", estilos["Normal"])
            )
            contenido.append(Spacer(1, 5))

    contenido.append(Spacer(1, 20))

    # Aviso legal
    contenido.append(Paragraph(
        "<b>AVISO IMPORTANTE</b>",
        estilos["Heading2"]
    ))

    contenido.append(Paragraph(
        "DermatologIA es un prototipo académico desarrollado con fines "
        "educativos y de investigación. Los resultados son experimentales, "
        "no constituyen un diagnóstico médico ni sustituyen la valoración "
        "de un profesional sanitario.",
        estilos["Normal"]
    ))

    documento.build(contenido)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# CONFIGURACIÓN GENERAL
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000/predict"


# Traducción de las categorías del modelo a español
NOMBRES_CATEGORIAS = {
    "1. Enfeksiyonel": "Infecciosas",
    "2. Ekzama": "Eccema",
    "3. Akne": "Acné",
    "4. Pigment": "Alteración de pigmentación",
    "5. Benign": "Benigno",
    "6. Malign": "Maligno"
}


def traducir_categoria(nombre):
    return NOMBRES_CATEGORIAS.get(nombre, nombre)


st.set_page_config(
    page_title="DermatologIA | Clasificación dermatológica",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# ESTILOS VISUALES
# --------------------------------------------------

st.markdown("""
    <style>
        .stApp {
            background-color: #F5F8FC;
        }

        h1 {
            color: #17365D;
            font-weight: 700;
        }

        h2, h3 {
            color: #24527A;
        }

        p, label {
            color: #40546A;
        }

        /* Botones */
        .stButton > button,
        .stButton > button p,
        .stButton > button span {
            color: #000000 !important;
        }

        .stButton > button {
            background-color: #DCEEF4 !important;
            border: 1px solid #176B87;
            border-radius: 8px;
            padding: 10px 20px;
            font-weight: 600;
        }

        .stButton > button:hover,
        .stButton > button:hover p,
        .stButton > button:hover span {
            color: #000000 !important;
            background-color: #BBDDE8 !important;
        }
        }

        [data-testid="stMetric"] {
            background-color: white;
            border: 1px solid #DCE6EF;
            padding: 18px;
            border-radius: 10px;
        }

        hr {
            border-color: #DCE6EF;
        }
    </style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CONTROL DE NAVEGACIÓN
# --------------------------------------------------

if "pagina" not in st.session_state:
    st.session_state.pagina = "inicio"


# ==================================================
# PANTALLA 1: INICIO
# ==================================================

if st.session_state.pagina == "inicio":

    st.write("")
    st.write("")

    # Cabecera
    st.title("DermatologIA")

    st.subheader(
        "Sistema inteligente de clasificación dermatológica"
    )

    st.caption(
        "Herramienta académica de apoyo para el análisis "
        "y clasificación de imágenes dermatológicas."
    )

    st.divider()

    st.write("")
    st.write("")

    # Botón central para acceder al análisis
    columna_izquierda, columna_central, columna_derecha = st.columns(
        [1, 2, 1]
    )

    with columna_central:

        st.write(
            "Accede al sistema para analizar una imagen "
            "dermatológica mediante inteligencia artificial."
        )

        if st.button(
            "Analizar mi problema dermatológico",
            type="primary",
            use_container_width=True
        ):
            st.session_state.pagina = "analisis"
            st.rerun()

    st.write("")
    st.write("")

    st.caption(
        "DermatologIA · Proyecto académico de Inteligencia Artificial y Big Data"
    )


# ==================================================
# PANTALLA 2: ANÁLISIS
# ==================================================

elif st.session_state.pagina == "analisis":

    # Cabecera y botón para volver
    columna_titulo, columna_volver = st.columns([4, 1])

    with columna_titulo:
        st.title("Análisis dermatológico")

        st.caption(
            "Carga una imagen para obtener una clasificación "
            "experimental mediante inteligencia artificial."
        )

    with columna_volver:
        st.write("")
        if st.button("← Volver al inicio"):
            st.session_state.pagina = "inicio"
            st.rerun()

    st.divider()

    # --------------------------------------------------
    # CARGA Y VISTA PREVIA DE LA IMAGEN
    # --------------------------------------------------

    columna_carga, columna_imagen = st.columns([1, 1])

    with columna_carga:

        st.subheader("1. Cargar imagen")

        st.write(
            "Selecciona una imagen dermatológica en formato "
            "JPG, JPEG o PNG."
        )

        uploaded_file = st.file_uploader(
            "Selecciona una imagen",
            type=["jpg", "jpeg", "png"]
        )

    with columna_imagen:

        st.subheader("2. Vista previa")

        if uploaded_file is not None:

            st.image(
                uploaded_file,
                caption="Imagen seleccionada",
                width=320
            )

        else:

            st.info(
                "La imagen seleccionada aparecerá aquí."
            )

    st.divider()

    # --------------------------------------------------
    # ANÁLISIS CON INTELIGENCIA ARTIFICIAL
    # --------------------------------------------------

    if uploaded_file is not None:

        if st.button(
            "🔬 Analizar imagen",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Analizando imagen con inteligencia artificial..."
            ):

                try:

                    # Preparar imagen para enviarla a la API
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    }

                    # Enviar imagen
                    response = requests.post(
                        API_URL,
                        files=files
                    )

                    # Comprobar respuesta
                    if response.status_code == 200:

                        # Guardar los resultados de la API
                        st.session_state.resultados = response.json()

                        # Guardar el nombre de la imagen
                        st.session_state.nombre_imagen = uploaded_file.name

                        # Guardar la imagen original para incluirla en el PDF
                        st.session_state.imagen_analizada = uploaded_file.getvalue()

                        # Cambiar a la tercera pantalla
                        st.session_state.pagina = "resultados"

                        # Actualizar la aplicación
                        st.rerun()

                    else:

                        st.error(
                            f"Error en la API: {response.text}"
                        )

                except requests.exceptions.RequestException as e:

                    st.error(
                        f"No se pudo conectar con la API: {e}"
                    )

    else:

        st.info(
            "Primero debes seleccionar una imagen para poder analizarla."
        )
# ==================================================
# PANTALLA 3: RESULTADOS
# ==================================================

elif st.session_state.pagina == "resultados":

    st.title("Resultados del análisis")

    st.caption(
        f"Imagen analizada: {st.session_state.get('nombre_imagen', '')}"
    )

    st.divider()

    # Recuperar los resultados guardados
    result = st.session_state.get("resultados")

    if result is not None:

        columna_resultado, columna_tabla = st.columns([1, 1])

        # COLUMNA IZQUIERDA: CATEGORÍA PREDICHA
        with columna_resultado:

            st.subheader("Categoría predicha")

            st.info(
    traducir_categoria(result["predicted_class"])
)

            st.metric(
                label="Puntuación del modelo",
                value=f"{result['confidence'] * 100:.2f}%"
            )

        # COLUMNA DERECHA: DISTRIBUCIÓN
        with columna_tabla:

            st.subheader("Distribución por categorías")

            scores = result["probabilities"]

            df_scores = pd.DataFrame({
    "Categoría": [
        traducir_categoria(nombre)
        for nombre in scores.keys()
    ],
    "Puntuación (%)": [
        value * 100 for value in scores.values()
    ]
})

            st.dataframe(
                df_scores,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

        # --------------------------------------------------
        # ACCIONES ADICIONALES
        # --------------------------------------------------

        columna_recomendaciones, columna_pdf = st.columns(2)

        with columna_recomendaciones:

            if st.button(
                "🩺 Recomendaciones médicas",
                use_container_width=True
            ):
                st.session_state.mostrar_recomendaciones = (
                    not st.session_state.get(
                        "mostrar_recomendaciones", False
                    )
                )

        
        with columna_pdf:

            # Generar el informe PDF
            pdf = generar_informe_pdf(
                result,
                st.session_state.get("nombre_imagen", "imagen")
            )

            st.download_button(
                label="📄 Descargar informe PDF",
                data=pdf,
                file_name="Informe_DermatologIA.pdf",
                mime="application/pdf",
                use_container_width=True
            )


        # Mostrar recomendaciones cuando se soliciten
        
        # --------------------------------------------------
        # RECOMENDACIONES SEGÚN LA CLASIFICACIÓN
        # --------------------------------------------------

        if st.session_state.get("mostrar_recomendaciones", False):

            st.subheader("Recomendaciones orientativas")

            # Recuperar puntuación y categoría
            confianza = result["confidence"]
            categoria = result["predicted_class"]

            # Umbral experimental del 75 %
            UMBRAL_CONFIANZA = 0.75

            # Si la clasificación no es suficientemente concluyente
            if confianza < UMBRAL_CONFIANZA:

                st.warning(
                    "La clasificación realizada por el sistema "
                    "no es suficientemente concluyente. La puntuación "
                    "obtenida es inferior al umbral orientativo del 75 %."
                )

                st.write(
                    "No es recomendable basarse en este resultado para "
                    "extraer conclusiones sobre el estado de la piel. "
                    "Se aconseja acudir a un dermatólogo para obtener "
                    "una valoración profesional."
                )

            else:

                # Recomendaciones específicas por categoría
                recomendaciones = {

                    "1. Enfeksiyonel": [
                        "Solicitar una valoración dermatológica para "
                        "identificar el posible origen de la alteración.",
                        "Mantener la zona limpia y evitar manipular "
                        "las lesiones.",
                        "No utilizar medicamentos ni tratamientos "
                        "por iniciativa propia.",
                        "Consultar con un profesional si aparecen "
                        "dolor, inflamación o cambios en la zona."
                    ],

                    "2. Ekzama": [
                        "Consultar con un dermatólogo para valorar "
                        "la posible causa de la alteración cutánea.",
                        "Utilizar productos de higiene suaves y evitar "
                        "aquellos que puedan irritar la piel.",
                        "Evitar rascarse para reducir el riesgo "
                        "de irritación y lesiones.",
                        "Observar si determinados productos o factores "
                        "ambientales empeoran los síntomas."
                    ],

                    "3. Akne": [
                        "Mantener una rutina de higiene facial suave.",
                        "Evitar manipular, apretar o rascar las lesiones.",
                        "Utilizar productos cosméticos adecuados para "
                        "el tipo de piel.",
                        "Consultar con un dermatólogo si las lesiones "
                        "persisten, empeoran o dejan cicatrices."
                    ],

                    "4. Pigment": [
                        "Utilizar protección solar de amplio espectro.",
                        "Evitar la exposición solar excesiva.",
                        "Observar posibles cambios en el tamaño, forma "
                        "o color de las manchas.",
                        "Solicitar una valoración dermatológica si la "
                        "alteración es nueva o presenta cambios."
                    ],

                    "5. Benign": [
                        "Recordar que esta clasificación automática "
                        "no confirma que una lesión sea benigna.",
                        "Observar posibles cambios en el tamaño, forma "
                        "o color de la lesión.",
                        "Evitar manipular la zona analizada.",
                        "Consultar con un dermatólogo si aparecen "
                        "cambios, sangrado, picor persistente "
                        "o cualquier característica inusual."
                    ],

                    "6. Malign": [
                        "Solicitar una valoración dermatológica "
                        "preferente para examinar la lesión.",
                        "No interpretar la predicción del sistema "
                        "como una confirmación de malignidad.",
                        "El profesional sanitario determinará si "
                        "son necesarias pruebas adicionales.",
                        "No retrasar la consulta por el resultado "
                        "obtenido mediante inteligencia artificial."
                    ]
                }

                st.success(
                    f"Clasificación con puntuación igual o superior "
                    f"al umbral orientativo: {confianza * 100:.2f} %."
                )

                st.write(
                    f"**Categoría identificada por el modelo: "
                    f"{traducir_categoria(categoria)}**"
                )

                # Mostrar recomendaciones correspondientes
                lista_recomendaciones = recomendaciones.get(categoria)

                if lista_recomendaciones:

                    for recomendacion in lista_recomendaciones:
                        st.markdown(f"- {recomendacion}")

                else:

                    st.warning(
                        "No hay recomendaciones disponibles para "
                        "esta categoría."
                    )

            st.caption(
            "Estas recomendaciones tienen carácter exclusivamente "
            "informativo y educativo. DermatologIA no realiza diagnósticos "
            "ni sustituye la valoración de un profesional sanitario."
            )


        st.divider()

        st.warning(
            "DermatologIA es un prototipo académico. "
            "Los resultados son experimentales y no constituyen "
            "un diagnóstico médico ni sustituyen la valoración "
            "de un profesional sanitario."
        )

        if st.button("Volver al análisis"):
            st.session_state.pagina = "analisis"
            st.rerun()

    else:

        st.error("No se han encontrado resultados del análisis.")

        if st.button("Volver al inicio"):
            st.session_state.pagina = "inicio"
            st.rerun()
