# Buscador de encuadres

Apunta con la cámara y la app busca la mejor foto del lugar, te guía hasta ella y le aplica un look. Todo se analiza en el móvil: las fotos no se envían a ningún sitio.

**Abrir la app:** https://srcoco723-afk.github.io/encuadres/

- **iPhone:** Safari > Compartir > Añadir a pantalla de inicio.
- **Android:** Chrome > menú > Instalar aplicación.

La primera vez descarga unos 31 MB. Después funciona sin conexión.

## Archivos

- `index.html`: pantallas, cámara, guía y looks
- `motor.js`: reconocimiento del lugar y puntuación de encuadres
- `rastreo.js`: seguimiento de la escena para la guía de apuntado
- `guia.js`: guía de fotografía por escenarios (recetas, ángulos, errores y luz). Para enseñarle una composición nueva, añade aquí una receta. `COMPONENTES` reúne las fotos distintas que se sacan de un mismo motivo (entero, a la mitad con cielo, al borde, detalle, dos juntos…)
- `ia/`: MediaPipe y modelos de visión de Google, DeepLab (zonas de la imagen, ADE20K) y NIMA de idealo, entrenado con fotos puntuadas por personas (todos Apache 2.0)
- `letra/`: tipografía Outfit (OFL)
- `sw.js`: guarda la app para usarla sin conexión. Cambia `V` al modificar archivos para que los móviles reciban la versión nueva.
