Fonts used by the site, self-hosted so it works offline. Both are under the SIL Open Font
License 1.1 (licence texts in this folder). Latin subsets, taken unmodified from the
Fontsource npm packages:

  libre-franklin-latin-var*.woff2   Libre Franklin (variable, weight 100-900), roman and italic
                                    @fontsource-variable/libre-franklin@5.2.8
  plex-mono-latin-*.woff2           IBM Plex Mono 400, 500
                                    @fontsource/ibm-plex-mono@5.3.0

The page doesn't load these .woff2 files directly: css/fonts.css embeds the same files as
base64 data: URIs, because browsers refuse font files from file:// URLs.

Not used any more (left over from the first design): newsreader-latin-var*.woff2 and
plex-sans-latin-*.woff2, with LICENSE-Newsreader-OFL.txt. They can be deleted.
