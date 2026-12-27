{
  buildNpmPackage,
  fetchFromGitHub,
  nodejs,
  lib,
}:

let
  # This helper has its own npm graph. Glob 10 cannot walk wildcard paths
  # with minimatch 11, so update both while preserving minimatch 3 callers.
  overrides = {
    "semver@6" = "6.3.2";
    "minimatch@>=9 <11" = "11.0.13";
    "serialize-javascript" = "7.1.5";
    glob = "14.0.9";
    tar = "$tar";
    diff = "8.0.4";
  };

  node-gyp-11_4_0 = buildNpmPackage rec {
    pname = "node-gyp";
    version = "11.4.0";

    src = fetchFromGitHub {
      owner = "nodejs";
      repo = "node-gyp";
      rev = "refs/tags/v${version}";
      hash = "sha256-VtomUV+0kTp34IuS0D0dR4ZMWpk4Ptpk1CBP8rdW2a4=";
    };

    # Backport node-gyp 13.2.0's tar 8 download handling. The checksum
    # must cover the entire response, including padding after the archive.
    patches = [ ./node-gyp-tar8.patch ];

    postPatch = ''
      substituteInPlace package.json \
        --replace-fail '"semver": "^7.3.5"' '"semver": "7.8.6"' \
        --replace-fail '"tar": "^7.4.3"' '"tar": "8.1.8"' \
        --replace-fail '"dependencies": {' '"overrides": ${builtins.toJSON overrides}, "dependencies": {'
      ln -s ${./node-gyp-11-4-0-package-lock.json} package-lock.json
    '';

    npmDepsHash = "sha256-rjWKnp6G/enQ3WwzOAedOtWMcgrVYPAxOChMeurU1kE=";

    npmDepsFetcherVersion = 2;

    dontNpmBuild = true;

    makeWrapperArgs = [ "--set npm_config_nodedir ${nodejs}" ];

    meta = {
      description = "Node.js native addon build tool";
      homepage = "https://github.com/nodejs/node-gyp";
      license = lib.licenses.mit;
      mainProgram = "node-gyp";
    };
  };
in
node-gyp-11_4_0
