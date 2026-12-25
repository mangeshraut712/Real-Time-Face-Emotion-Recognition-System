import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");

for (const [id, title] of [
  ["notes", "Project notes"],
  ["experiment", "Which regions change the score?"],
]) {
  test(`${id} dialog references its visible heading as its accessible name`, () => {
    const dialog = html.match(
      new RegExp(`<dialog\\b[^>]*\\bid="${id}"[^>]*>[\\s\\S]*?<\\/dialog>`),
    );
    assert.ok(dialog, `Missing ${id} dialog`);
    const openingTag = dialog[0].split(">")[0];
    const reference = openingTag.match(/\baria-labelledby="([^"]+)"/);
    assert.ok(reference, `${id} dialog must reference its heading`);
    const heading = dialog[0].match(
      /<h2\b[^>]*\bid="([^"]+)"[^>]*>([^<]+)<\/h2>/,
    );
    assert.ok(heading, `${id} dialog must have a heading with an ID`);
    assert.equal(reference[1], heading[1]);
    assert.equal(heading[2].trim(), title);
  });
}
