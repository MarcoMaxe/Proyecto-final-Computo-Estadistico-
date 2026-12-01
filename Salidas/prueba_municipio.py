import duckdb
con = duckdb.connect('EIC_2025_Simulada.duckdb', read_only=True)
vars_ = ['RADIO','SEPARACION4','HORNO','CLAVIVP','AUTOPROP','SERV_TV_PAGA',
         'SEPARACION1','LAVADORA','COMPUTADORA','INTERNET','TINACO','TELEFONO']
for v in vars_:
    q = f"""
    WITH t AS (SELECT CVEGEO c, {v} v FROM main.Viviendas_Simuladas
               WHERE {v} IS NOT NULL AND {v} NOT IN (9, 99)),
    g  AS (SELECT v, count(*) n FROM t GROUP BY v),
    m  AS (SELECT c, v, count(*) n FROM t GROUP BY c, v),
    mm AS (SELECT c, max(n) mx, sum(n) tot FROM m GROUP BY c)
    SELECT (SELECT max(n)/sum(n) FROM g) AS acc_moda_global,
           (SELECT sum(mx)/sum(tot) FROM mm) AS acc_moda_municipio"""
    a, b = con.execute(q).fetchone()
    print(f"{v:14s} global={a:.3f}  municipio={b:.3f}  ganancia={100*(b-a):+.1f} pp")
