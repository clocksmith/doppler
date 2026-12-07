# doppler-gpu (deprecated)

**`doppler-gpu` was renamed to [`dopplerx`](https://www.npmjs.com/package/dopplerx).**

This package contains no runtime. Version 0.8.0 depends on `dopplerx` and
re-exports it, so existing imports keep working, and every import prints a
deprecation warning. The `doppler-gpu` command runs the `dopplerx` quickstart.

Move to the current package:

```sh
npm uninstall doppler-gpu
npm install dopplerx
```

Then replace `doppler-gpu` with `dopplerx` in import specifiers; subpaths keep
their names (`doppler-gpu/host` becomes `dopplerx/host`). Subpaths that
`doppler-gpu` 0.7.x had already removed are not restored. See the
[migration guide](https://github.com/clocksmith/doppler/blob/main/docs/api/migration-0.2.md).

Versions 0.7.8 and earlier are the former runtime itself and are also deprecated.
