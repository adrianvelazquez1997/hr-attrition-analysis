import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="HR Attrition Report", layout="wide")

# -----------------------------
# Cargar datos
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/raw_data/Human_Resources.csv")

df = load_data()

# -----------------------------
# Paleta dark tipo Streamlit
# -----------------------------
PRIMARY = "#ff4b4b"      # color acento principal
SECONDARY = "#4da6ff"    # azul de apoyo
ACCENT = "#7fd1ff"       # azul claro
BG = "#0e1117"           # fondo general
AX_BG = "#262730"        # fondo de gráficos
TEXT = "#fafafa"         # texto claro
GRID = "#3b3f4a"         # grilla suave

sns.set_style("darkgrid")

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": AX_BG,
    "axes.edgecolor": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "axes.titlecolor": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.25,
    "legend.facecolor": AX_BG,
    "legend.edgecolor": GRID
})

# -----------------------------
# Función para estilizar ejes
# -----------------------------
def style_ax(ax, title=None, xlabel=None, ylabel=None, rotation=0):
    if title:
        ax.set_title(title, fontsize=11, color=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT)

    ax.tick_params(axis="x", rotation=rotation, colors=TEXT)
    ax.tick_params(axis="y", colors=TEXT)
    ax.grid(alpha=0.2, color=GRID)
    ax.set_facecolor(AX_BG)

    for spine in ax.spines.values():
        spine.set_color(GRID)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Navegación")
section = st.sidebar.radio("Ir a:", ["Resumen", "EDA"])

# -----------------------------
# Resumen
# -----------------------------
if section == "Resumen":
    st.title("📊 Análisis de Rotación de Empleados")

    st.markdown("""
    Este reporte analiza la rotación de empleados con el objetivo de identificar
    factores clave asociados al abandono laboral y apoyar la toma de decisiones
    en el área de Recursos Humanos.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total empleados", df.shape[0])
    col2.metric("Variables", df.shape[1])
    col3.metric(
        "Attrition (%)",
        round(df["Attrition"].value_counts(normalize=True).get("Yes", 0) * 100, 2)
    )

    st.markdown("---")

    st.subheader("Vista general del dataset")
    st.dataframe(df.head())

    st.subheader("Descripción")
    st.write("""
    El dataset reúne variables demográficas, salariales, de desempeño y satisfacción
    laboral. El análisis busca detectar patrones que puedan explicar la rotación
    de empleados dentro de la organización.
    """)

# -----------------------------
# EDA
# -----------------------------
elif section == "EDA":
    st.title("📈 Análisis Exploratorio de Datos")

    # Edad vs Attrition
    st.subheader("Edad vs Rotación")
    col1, col2 = st.columns([1.2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor(BG)
        
        df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[18, 25, 30, 35, 40, 45, 50, 60],
        labels=["18-25", "26-30", "31-35", "36-40", "41-45", "46-50", "51-60"]
        )

        sns.countplot(
            x="Age",
            hue="Attrition",
            data=df,
            palette=[SECONDARY, PRIMARY],
            ax=ax
        )

        style_ax(
            ax,
            title="Distribución de Attrition por Edad",
            xlabel="Edad",
            ylabel="Cantidad",
            rotation=45
        )

        legend = ax.legend(title="Attrition")
        if legend:
            plt.setp(legend.get_texts(), color=TEXT)
            plt.setp(legend.get_title(), color=TEXT)

        st.pyplot(fig)

    with col2:
        st.markdown("### Interpretación")
        st.write("""
        Este gráfico permite observar cómo se distribuye la rotación según la edad
        y detectar rangos etarios con mayor abandono laboral.
        """)

    st.markdown("---")

    # Variables categóricas
    st.subheader("Variables categóricas vs Attrition")
    categorical_cols = ["JobRole", "MaritalStatus", "JobInvolvement", "JobLevel"]

    for feature in categorical_cols:
        c1, c2 = st.columns([1.2, 1])

        with c1:
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor(BG)

            sns.countplot(
                x=feature,
                hue="Attrition",
                data=df,
                palette=[SECONDARY, PRIMARY],
                ax=ax
            )

            style_ax(
                ax,
                title=f"{feature} vs Attrition",
                xlabel=feature,
                ylabel="Cantidad",
                rotation=30
            )

            legend = ax.legend(title="Attrition")
            if legend:
                plt.setp(legend.get_texts(), color=TEXT)
                plt.setp(legend.get_title(), color=TEXT)

            st.pyplot(fig)

        with c2:
            st.markdown(f"### {feature}")
            st.write(f"""
            Este gráfico muestra la relación entre **{feature}** y la rotación,
            ayudando a identificar categorías con mayor probabilidad de abandono.
            """)

        st.markdown("---")

    # KDE DistanceFromHome
    st.subheader("Distancia desde casa al trabajo")
    left_df = df[df["Attrition"] == "Yes"]
    stayed_df = df[df["Attrition"] == "No"]

    col1, col2 = st.columns([1.2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor(BG)

        sns.kdeplot(
            left_df["DistanceFromHome"],
            label="Se marchan",
            fill=True,
            color=PRIMARY,
            ax=ax
        )
        sns.kdeplot(
            stayed_df["DistanceFromHome"],
            label="Se quedan",
            fill=True,
            color=SECONDARY,
            ax=ax
        )

        style_ax(
            ax,
            title="Distribución de DistanceFromHome",
            xlabel="Distancia desde casa al trabajo",
            ylabel="Densidad"
        )

        legend = ax.legend()
        if legend:
            plt.setp(legend.get_texts(), color=TEXT)

        st.pyplot(fig)

    with col2:
        st.markdown("### Interpretación")
        st.write("""
        Esta comparación permite evaluar si la distancia al trabajo se asocia
        con una mayor rotación de empleados.
        """)

    st.markdown("---")

    # Boxplot MonthlyIncome
    st.subheader("Ingreso mensual por rol")
    col1, col2 = st.columns([1.2, 1])

    with col1:
        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor(BG)

        sns.boxplot(
            x="MonthlyIncome",
            y="JobRole",
            data=df,
            color=SECONDARY,
            ax=ax
        )

        style_ax(
            ax,
            title="Distribución de ingresos por rol",
            xlabel="Ingreso mensual",
            ylabel="JobRole"
        )

        st.pyplot(fig)

    with col2:
        st.markdown("### Interpretación")
        st.write("""
        Este boxplot compara la distribución del ingreso mensual por rol y permite
        observar diferencias salariales entre posiciones.
        """)

    st.markdown("---")

    # Histogramas numéricos
    st.subheader("Distribución de variables numéricas")
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    hist_axes = numeric_df.hist(
        bins=30,
        figsize=(14, 10),
        color=PRIMARY,
        edgecolor=TEXT
    )

    for row in hist_axes:
        for ax in row:
            ax.set_facecolor(AX_BG)
            ax.tick_params(axis="x", colors=TEXT)
            ax.tick_params(axis="y", colors=TEXT)
            ax.xaxis.label.set_color(TEXT)
            ax.yaxis.label.set_color(TEXT)
            ax.title.set_color(TEXT)
            ax.grid(alpha=0.2, color=GRID)

            for spine in ax.spines.values():
                spine.set_color(GRID)

    fig = hist_axes[0][0].figure
    fig.patch.set_facecolor(BG)
    plt.suptitle("Histogramas de Variables Numéricas", fontsize=14, color=TEXT)
    plt.tight_layout()

    st.pyplot(fig)

    st.info("""
    Estos histogramas muestran la distribución general de las variables numéricas
    y ayudan a detectar dispersión, sesgos y columnas con poca variabilidad. Al 
    observar 
    """)