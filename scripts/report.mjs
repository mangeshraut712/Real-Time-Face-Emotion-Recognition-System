import { chromium } from "playwright";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(pathToFileURL(resolve("docs/engineering-report.html")).href);
  await page.evaluate(() => document.fonts.ready);
  const fits = await page
    .locator("section")
    .evaluateAll((pages) =>
      pages.every(
        (page) =>
          page.lastElementChild.previousElementSibling.getBoundingClientRect()
            .bottom <
          page.lastElementChild.getBoundingClientRect().top - 8,
      ),
    );
  if (!fits) throw new Error("Report text collides with the footer");
  await page.pdf({
    path: "docs/engineering-report.pdf",
    preferCSSPageSize: true,
    printBackground: true,
  });
} finally {
  await browser.close();
}
