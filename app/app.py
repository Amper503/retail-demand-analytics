import json
import os
import tempfile

import gradio as gr
import numpy as np
import pandas as pd

CARPETA = os.path.dirname(os.path.abspath(__file__))
PAQUETE = pd.read_pickle(os.path.join(CARPETA, "modelo_demanda_final.pickle"))
EJEMPLOS = pd.read_csv(os.path.join(CARPETA, "ejemplos_prueba.csv"))
with open(os.path.join(CARPETA, "rangos_entrenamiento.json"), encoding="utf-8") as archivo:
    RANGOS = json.load(archivo)

PREDICTORES = PAQUETE["predictores"]
PRECIO_MEDIO = PAQUETE["precio_medio_serie"]
DEMANDA_MEDIA = PAQUETE["demanda_media_serie"]
METRICAS = PAQUETE["metricas_prueba"]
SERIES = sorted(PRECIO_MEDIO)
TIENDAS = sorted({s.split("_")[0] for s in SERIES})
PRODUCTOS = sorted({s.split("_")[1] for s in SERIES})
CATEGORIA = (EJEMPLOS.assign(serie=EJEMPLOS["id_tienda"] + "_" + EJEMPLOS["id_producto"])
             .drop_duplicates("serie").set_index("serie")["categoria"].to_dict())
COLUMNAS_ENTRADA = ["id_tienda", "id_producto", "unidades_vendidas", "unidades_solicitadas",
                    "promocion", "epidemia", "descuento", "precio"]
NOMBRES = {"unidades_vendidas": "unidades vendidas", "unidades_solicitadas": "unidades solicitadas",
           "descuento": "descuento", "precio": "precio"}


def validar(datos):
    errores, avisos = [], []
    faltan = [c for c in COLUMNAS_ENTRADA if c not in datos.columns]
    if faltan:
        return ["Faltan columnas: " + ", ".join(faltan)], avisos
    datos["serie"] = datos["id_tienda"].astype(str).str.strip() + "_" + datos["id_producto"].astype(str).str.strip()
    desconocidas = sorted(set(datos.loc[~datos["serie"].isin(SERIES), "serie"]))
    if desconocidas:
        errores.append("Tienda-producto sin historial en el entrenamiento: " + ", ".join(desconocidas[:10]))
    numericas = ["unidades_vendidas", "unidades_solicitadas", "promocion", "epidemia", "descuento", "precio"]
    for columna in numericas:
        datos[columna] = pd.to_numeric(datos[columna], errors="coerce")
    if datos[numericas].isna().any().any():
        errores.append("Hay valores vacíos o no numéricos.")
    if (datos[["unidades_vendidas", "unidades_solicitadas", "descuento"]] < 0).any().any():
        errores.append("Las unidades y el descuento no pueden ser negativos.")
    if (datos["precio"] <= 0).any():
        errores.append("El precio debe ser mayor que cero.")
    if (~datos["promocion"].isin([0, 1]) | ~datos["epidemia"].isin([0, 1])).any():
        errores.append("Promoción y epidemia solo admiten 0 o 1.")
    if (datos["descuento"] > 100).any():
        errores.append("El descuento debe estar entre 0 y 100.")
    for columna, (minimo, maximo) in RANGOS.items():
        fuera = ((datos[columna] < minimo) | (datos[columna] > maximo)).sum()
        if fuera:
            avisos.append(f"{fuera} fila(s) con {NOMBRES[columna]} fuera del rango del entrenamiento "
                          f"({minimo:g}–{maximo:g}); la estimación es menos confiable.")
    return errores, avisos


def estimar(datos):
    entrada = datos.copy()
    entrada["precio_relativo"] = entrada["precio"] / entrada["serie"].map(PRECIO_MEDIO)
    entrada["demanda_media_serie"] = entrada["serie"].map(DEMANDA_MEDIA)
    return np.clip(PAQUETE["modelo"].predict(entrada[PREDICTORES]), 0, None)


def estimar_uno(tienda, producto, vendidas, solicitadas, promocion, epidemia, descuento, precio, real=None):
    datos = pd.DataFrame([{"id_tienda": tienda, "id_producto": producto, "unidades_vendidas": vendidas,
                           "unidades_solicitadas": solicitadas, "promocion": int(promocion),
                           "epidemia": int(epidemia), "descuento": descuento, "precio": precio}])
    errores, avisos = validar(datos)
    if errores:
        return "### No se puede estimar\n" + "\n".join(f"- {e}" for e in errores)
    serie = datos.loc[0, "serie"]
    valor = float(estimar(datos)[0])
    texto = [f"## Demanda estimada: **{valor:,.1f} unidades**",
             f"Serie **{serie}** · categoría {CATEGORIA.get(serie, '—')}",
             f"- Demanda media histórica de la serie: {DEMANDA_MEDIA[serie]:,.1f} u.",
             f"- Precio relativo frente a su promedio histórico: {precio / PRECIO_MEDIO[serie]:.2f}"]
    if real is not None:
        diferencia = real - valor
        texto.insert(1, f"Demanda real registrada: **{real:,.0f} unidades** · diferencia {diferencia:+.1f} u.")
    texto += [f"- Error típico del modelo en la prueba: RMSE {METRICAS['RMSE']:.2f} u. · MAE {METRICAS['MAE']:.2f} u."]
    cabecera = [t for t in texto if not t.startswith("- ")]
    detalle = "\n".join(t for t in texto if t.startswith("- "))
    return "\n\n".join(cabecera + [detalle] + [f"> ⚠️ {a}" for a in avisos])


def precio_sugerido(tienda, producto):
    serie = f"{tienda}_{producto}"
    return round(PRECIO_MEDIO.get(serie, 0.0), 2), f"Categoría: {CATEGORIA.get(serie, '—')}"


def ejemplo_real():
    fila = EJEMPLOS.sample(1).iloc[0]
    resultado = estimar_uno(fila["id_tienda"], fila["id_producto"], fila["unidades_vendidas"],
                            fila["unidades_solicitadas"], bool(fila["promocion"]), bool(fila["epidemia"]),
                            fila["descuento"], fila["precio"], real=fila["demanda"])
    return (fila["id_tienda"], fila["id_producto"], int(fila["unidades_vendidas"]), int(fila["unidades_solicitadas"]),
            bool(fila["promocion"]), bool(fila["epidemia"]), float(fila["descuento"]), float(fila["precio"]),
            f"Ejemplo real del {fila['fecha']} · categoría {fila['categoria']}", resultado)


def estimar_archivo(archivo):
    if archivo is None:
        return "Sube un archivo CSV.", None, None
    ruta = archivo if isinstance(archivo, str) else archivo.name
    datos = pd.read_csv(ruta)
    errores, avisos = validar(datos)
    if errores:
        return "### No se puede estimar\n" + "\n".join(f"- {e}" for e in errores), None, None
    datos["demanda_estimada"] = estimar(datos).round(2)
    resumen = [f"**{len(datos):,} filas estimadas.** Demanda estimada total: {datos['demanda_estimada'].sum():,.1f} u."]
    if "demanda" in datos.columns:
        error = pd.to_numeric(datos["demanda"], errors="coerce") - datos["demanda_estimada"]
        resumen.append(f"Con demanda real: MAE {error.abs().mean():.2f} u. · RMSE {np.sqrt((error ** 2).mean()):.2f} u.")
    resumen += [f"> ⚠️ {a}" for a in avisos]
    salida = os.path.join(tempfile.mkdtemp(), "demanda_estimada.csv")
    datos.drop(columns="serie").to_csv(salida, index=False, encoding="utf-8")
    return "\n\n".join(resumen), datos.drop(columns="serie").head(200), salida


def crear_app():
    with gr.Blocks(title="Estimación de demanda diaria") as app:
        gr.Markdown(
            "# Estimación de demanda diaria por tienda-producto\n"
            f"Modelo final: **{PAQUETE['nombre']}** · {PAQUETE['experimento']} · versión {PAQUETE['version']}. "
            f"Resultado en prueba (01/09/2023–30/01/2024): R² {METRICAS['R2']:.4f} · RMSE {METRICAS['RMSE']:.3f} · "
            f"MAE {METRICAS['MAE']:.3f}.\n\n"
            "La estimación usa las ventas y los pedidos del mismo día: es una estimación operativa de la demanda, "
            "no un pronóstico previo a la venta.")
        with gr.Tab("Estimación individual"):
            with gr.Row():
                with gr.Column():
                    tienda = gr.Dropdown(TIENDAS, value=TIENDAS[0], label="Tienda")
                    producto = gr.Dropdown(PRODUCTOS, value=PRODUCTOS[0], label="Producto")
                    info = gr.Markdown(f"Categoría: {CATEGORIA.get(SERIES[0], '—')}")
                    vendidas = gr.Number(value=100, minimum=0, precision=0, label="Unidades vendidas")
                    solicitadas = gr.Number(value=0, minimum=0, precision=0, label="Unidades solicitadas")
                    with gr.Row():
                        promocion = gr.Checkbox(label="Promoción activa")
                        epidemia = gr.Checkbox(label="Periodo de epidemia")
                    descuento = gr.Slider(0, 25, value=0, step=5, label="Descuento (%)")
                    precio = gr.Number(value=round(PRECIO_MEDIO[SERIES[0]], 2), minimum=0, label="Precio")
                    with gr.Row():
                        boton = gr.Button("Estimar demanda", variant="primary")
                        boton_ejemplo = gr.Button("Cargar ejemplo real")
                with gr.Column():
                    resultado = gr.Markdown("Completa los datos y pulsa **Estimar demanda**.")
            entradas = [tienda, producto, vendidas, solicitadas, promocion, epidemia, descuento, precio]
            boton.click(estimar_uno, inputs=entradas, outputs=resultado)
            boton_ejemplo.click(ejemplo_real, outputs=entradas + [info, resultado])
            tienda.input(precio_sugerido, inputs=[tienda, producto], outputs=[precio, info])
            producto.input(precio_sugerido, inputs=[tienda, producto], outputs=[precio, info])
        with gr.Tab("Estimación por archivo"):
            gr.Markdown("Sube un CSV con las columnas: " + ", ".join(f"`{c}`" for c in COLUMNAS_ENTRADA)
                        + ". Si incluye `demanda`, también se calcula el error. Puedes usar `plantilla_estimacion.csv` "
                        "o `ejemplos_prueba.csv`.")
            archivo = gr.File(label="Archivo CSV", file_types=[".csv"])
            boton_archivo = gr.Button("Estimar archivo", variant="primary")
            resumen = gr.Markdown()
            tabla = gr.Dataframe(label="Vista previa (hasta 200 filas)")
            descarga = gr.File(label="Descargar resultados")
            boton_archivo.click(estimar_archivo, inputs=archivo, outputs=[resumen, tabla, descarga])
    return app


if __name__ == "__main__":
    crear_app().launch()
