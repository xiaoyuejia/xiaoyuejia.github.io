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
- `script.js`: theme persistence, active-section navigation, image preview, and shared 3D model preview.
- `blog/index.html`: poetry and learning categories, with persistent year filters in `blog/blog.js`.
- `blog/poetry-2022.html`, `blog/poetry-2023.html`, `blog/poetry-2024.html`: 33 poems and sequences from the user's manuscripts (16 in 2022, 10 in 2023, and 7 in 2024), including original dates, line breaks, epigraphs, and prose afterwords. The December 2023 poem is titled “我记得你的故事里有纷飞的雪”, as clarified by the author; that line is presented as the title. Original dates are retained even when they differ from the manuscript's collection year.
- `assets/fonts/`: a self-hosted, approximately 310 KB serif subset covering all three Chinese poetry collections, with its open-source license and provenance.
- `assets/*-emblem.png`: school emblems shown with education entries; see `assets/README.md` for sources.
- `assets/portrait-blue.jpg`: user-provided blue-background profile photograph, displayed at its original aspect ratio.
- `assets/*.png`: user-provided research figures, robot prototype photographs, and utility model patent certificate. Paper figures are framed in CSS; full original images remain available through the image viewer.

The research project is listed as **under review**, not accepted. Only the user-selected paper screenshots are published; the full manuscript and original résumé are not included.

## Design references

The current layout follows the user's [Aoraku](https://aoraku.github.io/main/) reference and supplied screenshots: a cream background (`#f4efe4`) sampled from the user's Einsia screenshot, deep green text and accents, Times New Roman English typography, plain line icons, and generous spacing. Introductory key phrases have a warm highlight; research keywords are dark pill-shaped labels, including Embodied Visual Tracking. Original UCAS and Northeastern University marks appear above the introduction. The portrait has a fine border. Hobby appears between Blog and Get in Touch, covering languages, books and writing, cinema, and games. It remains standalone HTML/CSS/JavaScript, with no template code or framework imported.

The site follows the visitor's system theme and remembers an explicit theme choice across the homepage and blog. Each research or robotics project starts as a horizontal preview card and expands using a native details control. Cards lift slightly on hover, with motion disabled for visitors who request reduced motion. Mobile cards use a larger image above their text. Photographs and CAD cover previews fill their frames edge to edge; original images remain available on click. Diagrams use their figure crops. Project images open in a native modal with keyboard support, or as direct image links when JavaScript is unavailable.

The blog initially contains poetry only. Its learning category has an explicit empty state. Poetry is published in the original Chinese rather than translated; the manuscript itself is not uploaded. Add future posts as static pages and link them from `blog/index.html`. The GitHub Pages workflow copies both `assets/` and `blog/` into the deployed site.

## Interactive robot models

The underwater robot, volleyball robot, and inspection robot graduation projects each include a **View 3D model** link. They share a locally hosted model-viewer 4.4.0 component with drag rotation, wheel/pinch zoom, automatic rotation, a pause control, view reset, and a download of the selected GLB. Both the 3D library and models load only when the visitor opens a preview. Automatic rotation starts off when the visitor requests reduced motion.

The assemblies were tessellated with native OpenCascade at a 0.5 mm linear tolerance, then optimized and quantized for web delivery. The original CAD hierarchy, part placements, and source color are retained. The underwater asset is approximately 4.4 MB; the volleyball asset is approximately 12.5 MB; the inspection robot asset is approximately 10.4 MB and has its upright orientation baked into the GLB. The graduation project includes the user's full assembly screenshot, a sensing-head close-up, and an inspection trajectory plot in a stacked album. Its native details control expands all three images, with original images available on click. The original SolidWorks, STEP, and Parasolid source files are not published. See `assets/models/README.md` and `assets/vendor/README.md` for asset details.
