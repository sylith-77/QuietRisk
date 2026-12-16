// Run inside docs/readme-design. Only the five generated README PNGs are replaced.
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const names = ['banner', 'results', 'features', 'stack', 'decisions'];

async function main() {
  const options = process.env.CHROME_PATH
    ? { executablePath: process.env.CHROME_PATH }
    : { channel: process.env.BROWSER_CHANNEL || 'chrome' };
  const browser = await chromium.launch(options);
  try {
    const page = await browser.newPage({
      viewport: { width: 960, height: 820 },
      deviceScaleFactor: 3
    });
    page.on('pageerror', error => console.error(error.message));
    await page.goto(pathToFileURL(path.join(__dirname, 'index.html')).href);
    if (await page.locator('section').count() !== names.length) {
      throw new Error('카드 5개를 만들지 못했습니다. cards.js와 브라우저 콘솔을 확인하세요.');
    }

    // Prefer the original variable font if installed or supplied locally.
    const font = [
      process.env.NOTO_KR_FONT,
      path.join(__dirname, 'NotoSansKR-VF.ttf'),
      process.env.WINDIR && path.join(process.env.WINDIR, 'Fonts', 'NotoSansKR-VF.ttf')
    ].find(file => file && fs.existsSync(file));
    if (font) {
      await page.addStyleTag({ content:
        '@font-face{font-family:Noto;src:url("' + pathToFileURL(font).href +
        '") format("truetype");font-weight:100 900}' });
    }
    await page.addStyleTag({ content: 'section + section { margin-top: 0; }' });
    const fontReady = await page.evaluate(async () => {
      await document.fonts.ready;
      return document.fonts.load('700 18px Noto', '한글').then(fonts => fonts.length > 0).catch(() => false);
    });
    if (!fontReady) throw new Error('Noto Sans KR을 설치하거나 NOTO_KR_FONT에 글꼴 파일 경로를 지정하세요.');

    const images = [];
    for (const name of names) {
      // Render each section at the same origin to avoid fractional pixel offsets.
      await page.evaluate(id => {
        for (const el of document.querySelectorAll('section')) {
          el.style.display = el.id === id ? 'flow-root' : 'none';
        }
      }, name);
      const card = page.locator('#' + name);
      const overflow = await card.evaluate(el =>
        [el, ...el.querySelectorAll('*:not(svg):not(svg *)')]
          .filter(node => node.clientWidth > 0 && node.scrollWidth > node.clientWidth + 1)
          .map(node => node.className || node.tagName));
      if (overflow.length) throw new Error(name + ' 영역 넘침 ' + overflow.join(', '));
      images.push(await card.screenshot({ type: 'png' }));
    }

    const dir = path.resolve(__dirname, '..', 'images');
    fs.mkdirSync(dir, { recursive: true });
    names.forEach((name, i) => {
      const file = 'readme-' + name + '.png';
      fs.writeFileSync(path.join(dir, file), images[i]);
      console.log(file);
    });
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
