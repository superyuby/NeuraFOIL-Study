# NeuraFOIL · ¿Qué aporta la atención?

Una ResNet 1D predice la sustentación (Cl), la resistencia (Cd), la distribución de presión (Cp) y la fricción proyectada sobre el flujo (Cf) de un perfil alar. **El experimento cambia una sola operación** en el cabezal de Cl y Cd. Compara dar el mismo peso a las 200 posiciones de la cuerda con aprender cuánto pesa cada una.

Con tres semillas, la atención redujo un **2,68 %** el error medio de Cd en prueba y lo aumentó un **2,36 %** en validación. La diferencia es pequeña y los intervalos incluyen el cero. Se conserva el promedio como opción por defecto.

## Probar la red

Se incluyen dos modelos de PyTorch ya entrenados con la semilla 42. Para predecir basta con Python 3.10 o posterior, NumPy y PyTorch. Desde el directorio del repositorio, crea el entorno si aún no tienes uno.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --both --naca 2412 --aoa 5 --re 3000000
```

| Opción | Agregación | Parámetros | Cl del ejemplo | Cd del ejemplo |
|---|---|---:|---:|---:|
| `--no-attention` | Media aritmética | 462.454 | 0,712548 | 0,0111292 |
| `--attention` | Suma con pesos aprendidos | 462.582 | 0,727389 | 0,0107060 |
| `--both` | Ejecuta los dos modelos por separado | | | |

Cada opción carga los pesos que corresponden a su entrenamiento. Estos valores son predicciones para un ejemplo sin referencia CFD. Un Cd predicho menor no implica un error menor.

![Pesos sobre la cuerda y predicciones de presión y fricción para NACA 2412](results/prediction.png)

Arriba, el valor 1 representa un peso de 1/200. En este ejemplo, la red reduce la contribución de las últimas posiciones del perfil. Es una descripción de cómo agrega características internas. Por sí sola no identifica la causa física del drag.

```bash
python -m pip install matplotlib
python predict.py --both --plot runs/perfil.png --save runs/perfil.npz
```

El archivo NPZ contiene la geometría, los parámetros de flujo y los campos `cp`, `cf`, `coeffs` y `weights` con prefijo `mean_` o `attention_`. También puedes usar `--input caso.npz` en lugar de un NACA. El archivo debe incluir `airfoil_y`, `flow_params` y `cp_x` con el formato descrito más abajo.

## Qué cambia en el modelo

En [model.py](model.py), `AirfoilCpNet(attention=False)` y `AirfoilCpNet(attention=True)` comparten tres etapas de 48, 96 y 128 canales. FiLM condiciona las características con el ángulo de ataque y Reynolds. Los cabezales de Cp y Cf conservan la resolución espacial. El cabezal de coeficientes recibe un resumen de 128 valores junto a las tres condiciones de flujo.

Para cada columna de características $h_i$, la variante de atención calcula una puntuación con una consulta aprendida $q$. El *softmax* normaliza las puntuaciones sobre la cuerda.

$$
z_{\mathrm{media}}=\frac{1}{200}\sum_i h_i,
\qquad
z_{\mathrm{att}}=\sum_i \frac{\exp(q^\top h_i)}{\sum_j \exp(q^\top h_j)}h_i
$$

Los 128 valores de la consulta empiezan en cero. Con la misma semilla, las capas compartidas son idénticas y las dos redes parten del promedio uniforme. La atención se limita a la agregación final. Los campos Cp y Cf pueden variar tras entrenar porque los tres cabezales comparten el codificador.

Como antecedentes, [Ilse et al.](https://proceedings.mlr.press/v80/ilse18a.html) estudian la agregación por atención y [Lee et al.](https://proceedings.mlr.press/v97/lee19d.html) usan consultas aprendidas. Aquí usamos una sola consulta sobre las columnas de la ResNet, sin autoatención entre pares de posiciones.

## Entrenar y evaluar

[train.py](train.py) acepta las mismas opciones que la predicción. Para entrenar una pareja con una sola semilla, elige dos comandos separados o una ejecución con `--both`.

```bash
python train.py --no-attention --out runs/individual
python train.py --attention --out runs/individual
python predict.py --both --weights runs/individual --seed 42
```

Para repetir los seis entrenamientos del estudio, usa un directorio de salida nuevo. En Apple Silicon usamos `mps`. También se admiten `cpu` y `cuda`.

```bash
python train.py --both --seeds 42 43 44 --epochs 100 --batch 64 --device mps --out runs/replica
python compare.py --weights runs/replica --seeds 42 43 44 --split val
python compare.py --weights runs/replica --seeds 42 43 44 --split test --csv runs/replica/test.csv
```

Cada entrenamiento reinicia la semilla, usa AdamW con tasa inicial 0,0008, decaimiento de pesos 0,0005 y calendario coseno hasta 0,000001. Se reflejan aleatoriamente los perfiles durante el entrenamiento. La función objetivo combina el error relativo de Cp, sus diferencias entre estaciones, Cf, el error cuadrático de Cl y Cd normalizados y una aproximación física de Cl a partir de Cp. Se conserva el mínimo de la pérdida de validación por ejecución. Las pruebas se evalúan después de fijar los modelos.

### Datos necesarios

Los datos de entrenamiento se mantienen fuera de Git. [data.py](data.py) lee `data/` o el directorio indicado con `--data`. Este contiene un archivo `manifest.json` con tres listas disjuntas de nombres sin extensión, `full_train`, `full_val` y `full_test`. Para cada nombre debe existir un archivo NPZ con estas matrices de tipo `float32`.

| Campo | Forma | Contenido |
|---|---|---|
| `cp_x` | 200 | `np.linspace(0, 1, 200, dtype=np.float32)` |
| `airfoil_y` | 2 × 200 | Ordenadas en unidades de cuerda, extradós e intradós |
| `flow_params` | 3 | Seno y coseno de la incidencia y (Re − 2 000 000) / 4 000 000 |
| `cp`, `cf` | 2 × 200 cada una | Presión y fricción firmada en la dirección del flujo |
| `coeffs` | 2 | Cl y Cd en ese orden |

Solo los casos de entrenamiento determinan las estadísticas de normalización. Los modelos incluidos permiten predecir sin descargar los datos. Las pruebas automáticas ejercitan además los dos entrenamientos con datos sintéticos.

```bash
python -m unittest discover -s tests -v
```

## Resultados del estudio

Se usaron 1.000 simulaciones de OpenFOAM con 720 casos para entrenar, 80 para validar y 200 para evaluar. Cada cifra es la media de los errores absolutos medios de las tres semillas. Un cambio negativo favorece a la atención.

| Métrica | Media uniforme | Atención | Cambio |
|---|---:|---:|---:|
| Cd en validación | 0,00030031 | 0,00030740 | +2,36 % |
| Cd en prueba | 0,00035082 | 0,00034140 | −2,68 % |
| Cl en prueba | 0,021271 | 0,020517 | −3,54 % |
| Cp en prueba | 0,033221 | 0,032951 | −0,81 % |
| Cf en prueba | 0,00019069 | 0,00019412 | +1,80 % |
| Cd en prueba por encima de 12,5° en magnitud | 0,00108764 | 0,00109972 | +1,11 % |

En prueba, la diferencia media de error de Cd fue −0,00000942. El intervalo del 95 % al remuestrear los casos emparejados fue de −0,00002471 a +0,00000562. [compare.py](compare.py) promedia primero las diferencias por caso entre semillas y realiza 5.000 remuestreos. Esa incertidumbre es condicional a los seis modelos ya entrenados.

Solo hay 16 casos de prueba de ángulo alto. Los 200 casos de prueba quedaron fuera de los seis entrenamientos y su selección de época, aunque se habían utilizado para validar una versión anterior de NeuraFOIL. Los resultados no establecen que la atención generalice mejor a familias de perfiles nuevas.

[Validación por semilla](results/val.csv) · [Prueba por semilla](results/test.csv) · Python 3.12.10, PyTorch 2.16.0 y NumPy 2.5.5 en macOS ARM64.
