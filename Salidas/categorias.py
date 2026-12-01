
import duckdb
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

# =========================================================
# CONFIGURACION
# =========================================================

RUTA_BD = r"EIC_2025_Simulada.duckdb"
TABLA = "Viviendas_Simuladas"
RUTA_EXCEL = r"FD_viviendas.xlsx"

# Limite conservador de caracteres por celda
LIMITE_CELDA = 30000

# Filas que se consultan a DuckDB por bloque
TAMANO_LOTE = 10000

# Limite de filas por hoja de Excel
MAX_FILAS = 1048576


# =========================================================
# GENERADOR FD
# =========================================================

def generar_fd(ruta_bd, tabla, ruta_excel):

    con = duckdb.connect(ruta_bd, read_only=True)

    wb = Workbook(write_only=True)

    numero_hoja = 1
    ws = None
    filas_hoja = 0

    def crear_hoja():

        nonlocal numero_hoja, ws, filas_hoja

        ws = wb.create_sheet(f"FD_{numero_hoja}")

        ws.append([
            "Variable",
            "Bloque",
            "Cantidad de valores",
            "Valores únicos"
        ])

        filas_hoja = 1

        numero_hoja += 1

    def escribir_fila(datos):

        nonlocal filas_hoja

        if ws is None or filas_hoja >= MAX_FILAS:
            crear_hoja()

        ws.append(datos)
        filas_hoja += 1

    try:

        # Obtener columnas
        columnas = con.execute(
            f'SELECT * FROM "{tabla}" LIMIT 0'
        ).description

        nombres = [col[0] for col in columnas]

        print(f"Tabla: {tabla}")
        print(f"Variables encontradas: {len(nombres)}")

        crear_hoja()

        for i, variable in enumerate(nombres, 1):

            print(f"Procesando {i}/{len(nombres)}: {variable}")

            # Escapar identificador SQL
            columna_sql = '"' + variable.replace('"', '""') + '"'
            tabla_sql = '"' + tabla.replace('"', '""') + '"'

            query = f"""
                SELECT DISTINCT {columna_sql}
                FROM {tabla_sql}
                WHERE {columna_sql} IS NOT NULL
                ORDER BY {columna_sql}
            """

            cursor = con.execute(query)

            valores = []
            caracteres = 0
            cantidad = 0
            bloque = 1

            while True:

                lote = cursor.fetchmany(TAMANO_LOTE)

                if not lote:
                    break

                for registro in lote:

                    valor = str(registro[0])
                    longitud = len(valor)

                    # Agregar separador cuando corresponda
                    longitud_total = longitud + (2 if valores else 0)

                    if valores and caracteres + longitud_total > LIMITE_CELDA:

                        escribir_fila([
                            variable,
                            bloque,
                            cantidad,
                            ", ".join(valores)
                        ])

                        bloque += 1
                        valores = []
                        caracteres = 0

                    valores.append(valor)
                    caracteres += longitud + (2 if len(valores) > 1 else 0)
                    cantidad += 1

            # Escribir último bloque
            if valores:

                escribir_fila([
                    variable,
                    bloque,
                    cantidad,
                    ", ".join(valores)
                ])

            # Registrar variables sin valores no nulos
            if cantidad == 0:

                escribir_fila([
                    variable,
                    1,
                    0,
                    "(Sin valores no nulos)"
                ])

        # Guardar Excel
        wb.save(ruta_excel)

        print("\n================================")
        print("FD GENERADO CORRECTAMENTE")
        print("================================")
        print(f"Variables procesadas: {len(nombres)}")
        print(f"Archivo: {ruta_excel}")

    finally:
        con.close()


# =========================================================
# EJECUCION
# =========================================================

generar_fd(
    RUTA_BD,
    TABLA,
    RUTA_EXCEL
)
