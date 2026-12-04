# Dengtao Hu — Personal Homepage

An English academic homepage covering embodied AI research, robotics projects, education, skills, and honors. Built with HTML, CSS, and a small progressive-enhancement script. No installation or build step is needed.

## Preview locally

Open `index.html` directly, or run `python -m http.server 8765 --bind 127.0.0.1` in this directory and visit `http://127.0.0.1:8765`.

## Publish on GitHub Pages

Repository: `xiaoyuejia/xiaoyuejia.github.io`. Website: https://xiaoyuejia.github.io/

Open **Settings → Pages → Build and deployment → Source**, and select **GitHub Actions**. The included workflow publishes updates pushed to `main`. All local asset links are relative.

## Update content

- `index.html`: biography, research, projects, education, skills, and contact details.
- `styles.css`: responsive layout, typography, and print styling.
- `script.js`: active-section navigation and an accessible image viewer; images open directly without JavaScript.
- `assets/portrait-blue.jpg`: user-provided blue-background profile photograph, displayed at its original aspect ratio.
- `assets/*.png`: user-provided research figures, robot prototype photographs, and utility model patent certificate. Paper figures are framed in CSS; full original images remain available through the image viewer.

The research project is listed as **under review**, not accepted. Only the user-selected paper screenshots are published; the full manuscript and original résumé are not included.

## Design references

The visual refinement draws inspiration from [al-folio](https://github.com/alshedivat/al-folio) for light/dark themes and research presentation, [Minimal Light](https://github.com/yaoyao-liu/minimal-light) for restrained academic typography, and [Academic Pages](https://github.com/academicpages/academicpages.github.io) for clear organization of academic experience. The implementation remains standalone HTML/CSS/JavaScript, with no template code or framework imported.

The site follows the visitor's system theme and remembers an explicit theme choice. Project images open in a native modal with keyboard support, or as direct image links when JavaScript is unavailable.

## Interactive robot models

The volleyball robot and inspection robot graduation projects each include a **View 3D model** link. They share a locally hosted model-viewer 4.4.0 component with drag rotation, wheel/pinch zoom, automatic rotation, a pause control, view reset, and a download of the selected GLB. Both the 3D library and models load only when the visitor opens a preview. Automatic rotation starts off when the visitor requests reduced motion.

The assemblies were tessellated with native OpenCascade at a 0.5 mm linear tolerance, then optimized and quantized for web delivery. The original CAD hierarchy, part placements, and source color are retained. The volleyball asset is approximately 12.5 MB; the inspection robot asset is approximately 10.4 MB and has its upright orientation baked into the GLB. The graduation project includes the user's full assembly screenshot, a sensing-head close-up, and an inspection trajectory plot in a stacked album. Its native details control expands all three images, with original images available on click. The original SolidWorks, STEP, and Parasolid source files are not published. See `assets/models/README.md` and `assets/vendor/README.md` for asset details.
