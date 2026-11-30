---
title: AlbaBird
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: __SDK_VERSION__
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Identifica aves de la península ibérica por su canto
---

# AlbaBird

Clasificador de 50 aves de la península ibérica a partir de una grabación de su canto. Trabajo Fin de Grado
(Escuela Superior de Ingeniería Informática de Albacete). El audio se limpia, se trocea, se convierte en
espectrogramas y una red Xception estima las tres especies más probables.

Código y documentación: https://github.com/Chispa4013/TFG-Software

Las grabaciones de entrenamiento son de [Xeno-canto](https://xeno-canto.org) y las fotografías de Wikimedia
Commons, ambas con licencias Creative Commons; la atribución completa está en la propia aplicación.
