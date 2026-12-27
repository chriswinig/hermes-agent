import assert from "node:assert/strict";
import test from "node:test";
import ogs from "open-graph-scraper";

test("Spectrum link previews read Open Graph metadata from HTML", async () => {
  const { result } = await ogs({
    html: '<html><head><meta property="og:title" content="One &amp; Two"></head></html>',
  });
  assert.equal(result.ogTitle, "One & Two");
});
