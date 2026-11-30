# Configuration file for the Sphinx documentation builder.

import sys
from pathlib import Path

# Add repo root to PYTHONPATH so autodoc can find sft2d
sys.path.insert(0, str(Path(__file__).parents[1].resolve()))
## Updated here.

# -- Project information -----------------------------------------------------
project = 'SFT Simulation 2D and Analysis'
author = 'Soumyaranjan Dash'
copyright = '2025, Soumyaranjan Dash'

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_parser",                # Markdown support
    "nbsphinx",                   # Notebook support
    "sphinx.ext.autodoc",         # API docs from docstrings
    "sphinx.ext.autosummary",     # Generate summary tables
    "sphinx.ext.napoleon",        # Google/NumPy style docstrings
    "sphinx.ext.viewcode",        # Link to source code
    "sphinx_autodoc_typehints",   # Type hints in docs
    "sphinx_sitemap",             # sitemap.xml for search engines
]

# Generate autosummary pages automatically
autosummary_generate = True
autodoc_typehints = "description"

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# nbsphinx options
nbsphinx_execute = "never"
nbsphinx_allow_errors = True

# -- HTML output options -----------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_logo = 'logosft2d.jpg'
html_favicon = 'logosft2d.ico'


# -- Search engines ----------------------------------------------------------
# html_baseurl gives every page a canonical link; sphinx-sitemap writes sitemap.xml,
# which the root robots.txt of sr-dash.github.io lists.
html_baseurl = "https://sr-dash.github.io/SFT2D/"
sitemap_url_scheme = "{link}"

# Short site name in titles ("Page — SFT2D"), and link previews and meta descriptions
# from sphinxext-opengraph (each page's first paragraph, or its :og:description: field).
html_title = "SFT2D"
extensions.append("sphinxext.opengraph")
ogp_site_url = html_baseurl
ogp_site_name = "SFT2D"
ogp_image = html_baseurl + "_static/logosft2d.jpg"
ogp_image_alt = "SFT2D logo"
ogp_description_length = 155
ogp_enable_meta_description = True
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary">']
# _modules/ holds the highlighted source pages from sphinx.ext.viewcode: not for search results
sitemap_excludes = ["search.html", "genindex.html", "py-modindex.html", "_modules/*"]


def _landing_canonical(app, pagename, templatename, context, doctree):
    # The landing page is indexed at the folder address, not index.html
    if pagename == "index":
        context["pageurl"] = app.config.html_baseurl


def _sitemap_landing(app, exc):
    p = Path(app.outdir) / "sitemap.xml"
    if exc is None and p.exists():
        p.write_text(p.read_text().replace("/index.html</loc>", "/</loc>"))


def setup(app):
    app.connect("html-page-context", _landing_canonical)
    app.connect("build-finished", _sitemap_landing, priority=900)
