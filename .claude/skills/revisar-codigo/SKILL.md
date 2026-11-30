---
name: revisar-codigo
description: Flujo para auditar, corregir o refactorizar una parte de este proyecto (app Flask, preprocesado, entrenamiento) usando el catálogo docs/KNOWN_ISSUES.md. Usar cuando el usuario pida revisar, arreglar errores, modernizar o reformular código del TFG.
---

# Revisar / corregir código del TFG

El código es antiguo y sin tests. El usuario lo va a reformular: **prioriza entender y proponer sobre reescribir**.

## Flujo

1. **Acotar**: qué fichero/función. Leer solo eso (notebooks con skill `leer-notebook`).
2. **Cruzar con el catálogo**: `grep -n "KI-" docs/KNOWN_ISSUES.md` y leer solo las entradas del área. No re-auditar lo ya catalogado.
3. **Clasificar** cada hallazgo nuevo con el formato del catálogo (ID siguiente, severidad, ubicación, efecto, propuesta) y añadirlo.
4. **Proponer** al usuario el plan (qué issues, en qué orden) antes de cambios de más de ~30 líneas o que afecten al modelo.
5. **Corregir** en commits pequeños, uno por issue o grupo coherente. Mensaje: `fix(app): KI-07 sanear nombre de fichero subido`.
6. **Verificar**:
   - App: arranque + una petición real (skill `ejecutar-app`).
   - Preprocesado: skill `pipeline-audio` regla 2.
   - Si no se puede verificar (sin GPU, sin dataset), decirlo explícitamente.
7. **Cerrar** la entrada en KNOWN_ISSUES (`Estado: resuelto en <commit>`).

## Prioridad sugerida

1. Bloqueantes de ejecución (KI-06 modelo global, KI-08 rutas Windows).
2. Corrección del resultado (KI-01…KI-05 paridad train/inferencia, KI-15 nombres de especies).
3. Seguridad (KI-07, KI-10, KI-11).
4. Reproducibilidad (KI-20+: semilla, API Xeno-canto v3, pesos sin script).
5. Estructura (módulos, tests, config) — ver arquitectura objetivo en `docs/DESIGN.md` §7.

## No hacer

- No tocar el `.h5` ni cambiar la arquitectura de `cargar_modelo()` sin re-entrenar.
- No "limpiar" los outputs de los notebooks sin preguntar (son la evidencia de los resultados).
- No borrar los `templates/*.bak` sin preguntar.
