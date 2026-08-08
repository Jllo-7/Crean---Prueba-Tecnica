# Modelo operativo

## 1. Generación y actualización del resultado

`scripts/run_pipeline.py` es el único proceso que calcula resultados
nuevos. Hace todo de un tirón: trae los datos, los limpia, define quién
adoptó de verdad, valida qué variables sirven, comprueba si el segmento
de negocio alcanza o hace falta ver el comportamiento con más detalle,
entrena y compara un banco de varios modelos candidatos (no solo 2),
calcula la recomendación con la información más reciente, y guarda todo
en una carpeta (`artifacts/`). Con los datos reales de este proyecto
(860,223 clientes), esto toma entre 30 y 45 minutos -- la mayor parte del
tiempo se va en comparar 6 modelos de adopción con validación cruzada de
5 pliegues, y en comparar el modelo único contra uno por segmento con
pruebas de hipótesis pareadas — ese tiempo es el costo de comparar con
evidencia en vez de asumir.

El tablero (`app/dashboard.py`) **solo lee lo que ya está calculado en
`artifacts/`** — nunca vuelve a entrenar nada en el momento en que
alguien lo abre. Esto es a propósito: así el cálculo pesado (que toma
minutos) queda separado de la experiencia de quien solo quiere ver el
resultado (que debe ser instantánea), y siempre queda claro qué versión
de los números se está mostrando.

```
data/*.db  →  scripts/run_pipeline.py  →  artifacts/*  →  app/dashboard.py
                  ↑ se corre periódicamente                ↑ solo lee, siempre disponible
```

## 2. Frecuencia de actualización

- **Recalcular los resultados**: una vez al mes. ¿Por qué mensual? Porque
  los saldos de Ahorros/Corriente/Bolsillos/Fiducuenta no se actualizan
  más seguido que eso en los datos que tenemos — no tendría sentido
  recalcular más rápido de lo que cambia la información de entrada. Si
  el negocio lo necesita, CDT/Inversión Virtual/Invesbot sí tienen datos
  casi diarios y se podría ajustar solo esa parte.
- **Volver a entrenar los modelos** (no solo recalcular con los mismos
  modelos, sino ajustarlos de nuevo con datos más recientes): cada tres
  meses, o antes si el reporte de salud del modelo (ver abajo) muestra
  que algo se dañó.
- **Revisar los supuestos de negocio** (las tasas de interés que se
  usan, el colchón de seguridad, el porcentaje de plata que migra de
  producto): cada tres meses, junto con el equipo de negocio — estos
  números vienen del mercado, no del modelo, y cambian a su propio ritmo.

## 3. Monitoreo de desempeño del modelo

Cada mes, los clientes que se scorearon el mes anterior ya tienen un
resultado real: adoptaron o no adoptaron. Esto permite comparar,
automáticamente y sin esperar nada especial, lo que el modelo predijo
contra lo que realmente pasó. Se revisan tres cosas:

- **¿El modelo sigue acertando tan bien como cuando se entrenó?** Si la
  precisión cae de forma sostenida, es señal de que dejó de funcionar
  tan bien.
- **¿La proporción de clientes que realmente adoptan se parece a la que
  el modelo predijo?**
- **¿El perfil de los clientes cambió mucho?** (por ejemplo, si de
  repente entran muchos más clientes jóvenes o de un segmento distinto
  al que había cuando se entrenó el modelo) — si cambia mucho, hay que
  revisar si el modelo sigue siendo válido para ese nuevo tipo de cliente.

**Regla simple para decidir si hay que reentrenar**: si la precisión cae
más de 3 puntos porcentuales respecto a cuando se entrenó, o si el
perfil de clientes cambió de forma importante, se reentrena antes de
esperar los tres meses normales.

## 4. Mantenimiento y evolución

- **Todos los supuestos de negocio están en un solo archivo**
  (`config.py`), cada uno con una nota explicando por qué se eligió ese
  número. Cambiar una tasa o un plazo es cambiar una línea, no
  reescribir el proyecto — y ese cambio queda registrado y es fácil de
  revisar.
- **Cada paso revisa que los datos tengan la forma correcta** antes de
  pasar al siguiente. Si una fuente de datos cambia sin avisar (por
  ejemplo, le cambian el nombre a una columna), el proceso se detiene ahí
  mismo con un mensaje claro, en vez de seguir de largo y entregar un
  resultado calculado con información incompleta o mal leída.
- **Ya hay margen para crecer**: dos de las tablas de productos
  (Inversión Virtual/CDT e Invesbot) tienen datos casi todos los días —
  si el negocio quiere acortar el tiempo de espera para confirmar si un
  cliente adoptó, hay suficiente detalle en los datos para intentarlo
  sin rediseñar el proceso desde cero.

## 5. Limitación operativa relevante

Solo pudimos comprobar los resultados contra ~10 meses reales, no los 12
meses que pidió el negocio, porque los datos disponibles solo cubren
~13 meses en total. A medida que pase más tiempo desde el lanzamiento de
la App, conviene mover la fecha de corte hacia adelante para acercarse a
una comprobación de 12 meses reales — esto es un ajuste de mantenimiento
que ya se sabe que hay que hacer, no un defecto escondido.
