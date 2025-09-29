import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# Configuración de la página
st.set_page_config(
    page_title="Análisis del Titanic",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("🚢 Análisis Exploratorio del Dataset Titanic")
st.markdown("---")

# Cargar datos
@st.cache_data
def load_data():
    df = pd.read_csv('titanic.csv')
    return df

df = load_data()

# Sidebar para navegación
st.sidebar.title("Navegación")
page = st.sidebar.selectbox(
    "Selecciona una sección:",
    ["Resumen de Datos", "Análisis Univariado", "Análisis Bivariado", "Modelos de Clasificación", "Predicciones"]
)

if page == "Resumen de Datos":
    st.header("📊 Resumen de Datos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Información General")
        st.write(f"**Número de filas:** {df.shape[0]}")
        st.write(f"**Número de columnas:** {df.shape[1]}")
        st.write(f"**Tasa de supervivencia:** {df['Survived'].mean():.2%}")
        
        st.subheader("Primeras 10 filas")
        st.dataframe(df.head(10))
    
    with col2:
        st.subheader("Información de Columnas")
        info_df = pd.DataFrame({
            'Columna': df.columns,
            'Tipo': df.dtypes,
            'Valores Nulos': df.isnull().sum(),
            'Porcentaje Nulos': (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(info_df)
        
        st.subheader("Estadísticas Descriptivas")
        st.dataframe(df.describe())

elif page == "Análisis Univariado":
    st.header("📈 Análisis Univariado")
    
    # Variables categóricas
    st.subheader("Variables Categóricas")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Supervivencia
        survived_counts = df['Survived'].value_counts().reset_index()
        survived_counts.columns = ['Supervivencia', 'Cantidad']
        fig_survived = px.bar(
            survived_counts,
            x='Supervivencia', y='Cantidad',
            title="Distribución de Supervivencia",
            labels={'Supervivencia': 'Supervivencia (0=No, 1=Sí)', 'Cantidad': 'Cantidad'}
        )
        st.plotly_chart(fig_survived, use_container_width=True)
        
        # Clase de pasajero
        pclass_counts = df['Pclass'].value_counts().reset_index()
        pclass_counts.columns = ['Clase', 'Cantidad']
        fig_pclass = px.bar(
            pclass_counts,
            x='Clase', y='Cantidad',
            title="Distribución por Clase de Pasajero",
            labels={'Clase': 'Clase', 'Cantidad': 'Cantidad'}
        )
        st.plotly_chart(fig_pclass, use_container_width=True)
    
    with col2:
        # Sexo
        sex_counts = df['Sex'].value_counts().reset_index()
        sex_counts.columns = ['Sexo', 'Cantidad']
        fig_sex = px.pie(
            sex_counts,
            values='Cantidad', names='Sexo',
            title="Distribución por Sexo"
        )
        st.plotly_chart(fig_sex, use_container_width=True)
        
        # Puerto de embarque
        embarked_counts = df['Embarked'].value_counts().reset_index()
        embarked_counts.columns = ['Puerto', 'Cantidad']
        fig_embarked = px.bar(
            embarked_counts,
            x='Puerto', y='Cantidad',
            title="Distribución por Puerto de Embarque",
            labels={'Puerto': 'Puerto', 'Cantidad': 'Cantidad'}
        )
        st.plotly_chart(fig_embarked, use_container_width=True)
    
    # Variables numéricas
    st.subheader("Variables Numéricas")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Edad
        fig_age = px.histogram(
            df, x='Age', nbins=30,
            title="Distribución de Edad",
            labels={'Age': 'Edad', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_age, use_container_width=True)
        
        # Hermanos/Cónyuges
        sibsp_counts = df['SibSp'].value_counts().reset_index()
        sibsp_counts.columns = ['Numero', 'Cantidad']
        fig_sibsp = px.bar(
            sibsp_counts,
            x='Numero', y='Cantidad',
            title="Distribución de Hermanos/Cónyuges a Bordo",
            labels={'Numero': 'Número', 'Cantidad': 'Cantidad'}
        )
        st.plotly_chart(fig_sibsp, use_container_width=True)
    
    with col2:
        # Tarifa
        fig_fare = px.histogram(
            df, x='Fare', nbins=40,
            title="Distribución de Tarifa",
            labels={'Fare': 'Tarifa', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_fare, use_container_width=True)
        
        # Padres/Hijos
        parch_counts = df['Parch'].value_counts().reset_index()
        parch_counts.columns = ['Numero', 'Cantidad']
        fig_parch = px.bar(
            parch_counts,
            x='Numero', y='Cantidad',
            title="Distribución de Padres/Hijos a Bordo",
            labels={'Numero': 'Número', 'Cantidad': 'Cantidad'}
        )
        st.plotly_chart(fig_parch, use_container_width=True)

elif page == "Análisis Bivariado":
    st.header("🔍 Análisis Bivariado")
    st.markdown("Relación entre variables y la supervivencia")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Clase vs Supervivencia
        survival_by_class = df.groupby('Pclass')['Survived'].mean().reset_index()
        fig_class = px.bar(
            survival_by_class, x='Pclass', y='Survived',
            title="Tasa de Supervivencia por Clase",
            labels={'Pclass': 'Clase', 'Survived': 'Tasa de Supervivencia'}
        )
        st.plotly_chart(fig_class, use_container_width=True)
        
        # Sexo vs Supervivencia
        survival_by_sex = df.groupby('Sex')['Survived'].mean().reset_index()
        fig_sex = px.bar(
            survival_by_sex, x='Sex', y='Survived',
            title="Tasa de Supervivencia por Sexo",
            labels={'Sex': 'Sexo', 'Survived': 'Tasa de Supervivencia'}
        )
        st.plotly_chart(fig_sex, use_container_width=True)
        
        # Puerto vs Supervivencia
        survival_by_embarked = df.groupby('Embarked')['Survived'].mean().reset_index()
        fig_embarked = px.bar(
            survival_by_embarked, x='Embarked', y='Survived',
            title="Tasa de Supervivencia por Puerto de Embarque",
            labels={'Embarked': 'Puerto', 'Survived': 'Tasa de Supervivencia'}
        )
        st.plotly_chart(fig_embarked, use_container_width=True)
    
    with col2:
        # Edad vs Supervivencia
        fig_age = px.histogram(
            df, x='Age', color='Survived', nbins=30,
            title="Distribución de Edad por Supervivencia",
            labels={'Age': 'Edad', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_age, use_container_width=True)
        
        # Tarifa vs Supervivencia
        fig_fare = px.box(
            df, x='Survived', y='Fare',
            title="Distribución de Tarifa por Supervivencia",
            labels={'Survived': 'Supervivencia (0=No, 1=Sí)', 'Fare': 'Tarifa'}
        )
        st.plotly_chart(fig_fare, use_container_width=True)
        
        # Matriz de correlación
        numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
        corr_matrix = df[numeric_cols].corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            title="Matriz de Correlación",
            color_continuous_scale='RdBu_r',
            aspect="auto"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

elif page == "Modelos de Clasificación":
    st.header("🤖 Modelos de Clasificación")
    
    # Cargar resultados de comparación
    try:
        results_df = pd.read_csv('titanic_model_comparison.csv', index_col=0)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Comparación de Precisión de Modelos")
            st.dataframe(results_df.style.format({'Precisión': '{:.4f}'}))
            
            # Mejor modelo
            best_model = results_df.index[0]
            best_accuracy = results_df.iloc[0, 0]
            st.success(f"**Mejor modelo:** {best_model} con precisión de {best_accuracy:.4f}")
        
        with col2:
            # Gráfico de comparación
            fig_comparison = px.bar(
                results_df.reset_index(),
                x='index', y='Precisión',
                title="Comparación de Precisión de Modelos",
                labels={'index': 'Modelo/Variable', 'Precisión': 'Precisión'}
            )
            fig_comparison.update_xaxis(tickangle=45)
            st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Entrenar modelo completo para matriz de confusión
        st.subheader("Matriz de Confusión - Modelo Completo")
        
        # Preprocesamiento
        df_model = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
        
        numerical_features = ['Age', 'Fare', 'SibSp', 'Parch']
        categorical_features = ['Pclass', 'Sex', 'Embarked']
        
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        X = df_model.drop('Survived', axis=1)
        y = df_model['Survived']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(solver='liblinear', random_state=42))
        ])
        
        model_pipeline.fit(X_train, y_train)
        y_pred = model_pipeline.predict(X_test)
        
        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            title="Matriz de Confusión",
            labels=dict(x="Predicción", y="Valor Real", color="Cantidad"),
            x=['No Sobrevivió', 'Sobrevivió'],
            y=['No Sobrevivió', 'Sobrevivió']
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Métricas adicionales
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Precisión", f"{accuracy:.4f}")
        with col2:
            st.metric("Precisión (Clase 1)", f"{report['1']['precision']:.4f}")
        with col3:
            st.metric("Recall (Clase 1)", f"{report['1']['recall']:.4f}")
            
    except FileNotFoundError:
        st.error("No se encontraron los resultados de los modelos. Ejecuta primero el análisis de modelos.")

elif page == "Predicciones":
    st.header("🔮 Predicciones Interactivas")
    st.markdown("Utiliza el modelo entrenado para predecir la supervivencia de un pasajero")
    
    # Entrenar modelo
    @st.cache_resource
    def train_model():
        df_model = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
        
        numerical_features = ['Age', 'Fare', 'SibSp', 'Parch']
        categorical_features = ['Pclass', 'Sex', 'Embarked']
        
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        X = df_model.drop('Survived', axis=1)
        y = df_model['Survived']
        
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(solver='liblinear', random_state=42))
        ])
        
        model_pipeline.fit(X, y)
        return model_pipeline
    
    model = train_model()
    
    # Inputs del usuario
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox("Clase del Pasajero", [1, 2, 3])
        sex = st.selectbox("Sexo", ["male", "female"])
        age = st.slider("Edad", 0, 100, 30)
        sibsp = st.slider("Hermanos/Cónyuges a Bordo", 0, 8, 0)
    
    with col2:
        parch = st.slider("Padres/Hijos a Bordo", 0, 6, 0)
        fare = st.slider("Tarifa", 0.0, 500.0, 50.0)
        embarked = st.selectbox("Puerto de Embarque", ["S", "C", "Q"])
    
    # Crear DataFrame para predicción
    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Embarked': [embarked]
    })
    
    # Realizar predicción
    if st.button("Predecir Supervivencia", type="primary"):
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success("🎉 El pasajero habría SOBREVIVIDO")
            else:
                st.error("💀 El pasajero NO habría sobrevivido")
        
        with col2:
            st.write("**Probabilidades:**")
            st.write(f"No Supervivencia: {probability[0]:.2%}")
            st.write(f"Supervivencia: {probability[1]:.2%}")
        
        # Gráfico de probabilidades
        prob_df = pd.DataFrame({
            'Resultado': ['No Sobrevive', 'Sobrevive'],
            'Probabilidad': probability
        })
        
        fig_prob = px.bar(
            prob_df, x='Resultado', y='Probabilidad',
            title="Probabilidades de Supervivencia",
            color='Resultado',
            color_discrete_map={'No Sobrevive': 'red', 'Sobrevive': 'green'}
        )
        st.plotly_chart(fig_prob, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("**Desarrollado para el análisis del dataset Titanic** 🚢")

