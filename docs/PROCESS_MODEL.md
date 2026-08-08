# Modelo de procesos

## 1. Roles y responsables

- **El cliente**: la persona dueña de los productos del banco, que
  eventualmente podría usar la App.
- **Los sistemas del banco**: de donde salen los datos (en este
  proyecto, las 7 bases de `data/`; en producción real, los sistemas
  transaccionales del banco).
- **El proceso de datos** (`pipeline` + `architecture` en el código):
  trae la información, la limpia, y arma la tabla lista para analizar.
- **El motor de cálculo** (`logic` en el código): calcula quién es
  propenso a invertir y cuánto invertiría.
- **El equipo comercial / asesor**: usa la lista de clientes priorizados
  para contactar (llamada, mensaje en la App, oferta del asesor).
- **La App de Inversiones**: donde el cliente finalmente se afilia y
  empieza a invertir.
- **El equipo de datos de CREAN**: mantiene el modelo actualizado, revisa
  si sigue funcionando bien, y ajusta los supuestos de negocio cuando
  haga falta.
- **El equipo de negocio/producto**: define las metas, decide los
  umbrales de a quién contactar, y usa el tablero para priorizar el
  lanzamiento.

## 2. Flujo de información

```mermaid
flowchart TD
    subgraph Fuentes["Sistemas del banco (de donde sale la información)"]
        A1[Clientes]
        A2["Ahorros / Corriente"]
        A3[Bolsillos]
        A4[Fiducuenta]
        A5["CDT / Inversión Virtual"]
        A6[Invesbot]
        A7["Ingreso estimado"]
    end

    subgraph Pipeline["Proceso de datos: trae y limpia la información"]
        B1["Trae los datos"]
        B2["Limpia: quita duplicados, corrige valores absurdos"]
        B3["Revisa que todo tenga la forma correcta"]
        B4["Arma la tabla por cliente, a una fecha de corte"]
    end

    subgraph Logic["Motor de cálculo"]
        C1["Define quién adoptó de verdad + cuánta plata ociosa tiene cada uno"]
        C2["Calcula la probabilidad de adopción de cada cliente"]
        C3["Calcula cuánto invertiría cada cliente"]
        C4["Aplica los modelos al momento actual"]
        C5["Suma todo: tamaño total de la oportunidad"]
    end

    subgraph Salida["Lo que se entrega"]
        D1["Ficha de cada cliente (probabilidad, monto esperado)"]
        D2["Resumen del tamaño del negocio"]
        D3["Reporte de salud del modelo"]
    end

    subgraph Consumo["Quién lo usa"]
        E1["Equipo comercial: decide a quién contactar"]
        E2["Tablero: para priorizar el lanzamiento"]
        E3["App de Inversiones: donde el cliente se afilia"]
        E4["Monitoreo: revisa si el modelo sigue funcionando bien"]
    end

    A1 & A2 & A3 & A4 & A5 & A6 & A7 --> B1 --> B2 --> B3 --> B4
    B4 --> C1 --> C2 --> C4
    C1 --> C3 --> C4
    C4 --> C5
    C4 --> D1
    C5 --> D2
    D1 --> E1 --> E3
    D2 --> E2
    E3 -->|"lo que el cliente realmente hace, se refleja en los datos"| A2 & A3 & A4 & A5 & A6
    E3 --> D3 --> E4
    E4 -->|"si el modelo se desactualiza, se vuelve a entrenar"| C1

    style Fuentes fill:#f5f5f5,stroke:#999
    style Pipeline fill:#e6f0fa,stroke:#0072B2
    style Logic fill:#fdf0e0,stroke:#D55E00
    style Salida fill:#e8f5e9,stroke:#009E73
    style Consumo fill:#f3e8fb,stroke:#CC79A7
```

## 3. Puntos de decisión

1. **¿A este cliente lo cuento como oportunidad?** — si ya tiene un
   producto de inversión, no entra a la lista de "propensos a adoptar",
   entra a la lista de "podría cambiar de producto" (canibalización),
   que es un cálculo distinto.
2. **¿A este cliente se le contacta?** — negocio decide el umbral (por
   ejemplo, "contactar solo al 20% con mayor probabilidad"), no está
   fijo en el modelo.
3. **¿Qué tasa se usa para contarle al cliente cuánto está perdiendo?**
   — se puede elegir entre tres escenarios (bajo, medio, alto) en el
   tablero, según qué tan conservador se quiera ser.
4. **¿El modelo todavía sirve o hay que reentrenarlo?** — se revisa
   periódicamente comparando lo que el modelo predijo contra lo que
   realmente pasó (ver `docs/OPERATING_MODEL.md`).

## 4. Integración con procesos existentes

| Proceso de CREAN | Cómo esta solución le aporta |
|---|---|
| **Conciliar transacciones y contabilidad** | El proceso de datos es el único punto donde se leen los saldos — si una fuente cambia de formato, se detecta ahí mismo, antes de que dañe silenciosamente el resto del cálculo. |
| **Gestionar ingresos y gastos (monetización)** | El cálculo de "cuánto pierde el cliente por no invertir" y el tamaño total de la oportunidad son justamente el caso de negocio: cuánta plata nueva podría entrar, cuánta es solo un traslado interno. |
| **Gestionar el uso del servicio** | La ficha de cada cliente le dice al equipo comercial a quién ofrecerle la App primero y con qué argumento (el costo de no invertir, en pesos). |
| **Administrar información** | Cada número se puede rastrear hasta su origen (ver `docs/DATA_MODEL.md`) — no hay ningún valor que "aparezca de la nada". |
| **Monitorear el servicio** | El reporte de salud del modelo (qué tan bien sigue acertando) es la base para saber si algo se dañó o desactualizó. |
| **Afiliar / Desafiliar al servicio** | Se prioriza plata realmente nueva para el banco; la plata que solo cambia de producto se reporta aparte, para no confundir "cliente nuevo de la App" con "cliente que solo se cambió de cajón". |
| **Administrar el servicio (acuerdos, parámetros)** | Todos los supuestos de negocio (tasas, colchón de seguridad, umbrales) están en un solo archivo (`config.py`) — cambiar un número de negocio es cambiar una línea, no reescribir el proyecto. |
