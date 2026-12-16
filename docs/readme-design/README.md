# QuietRisk README 이미지 편집

저장소를 ZIP으로 내려받아 압축을 풀거나 Git으로 복제합니다. 이 폴더의 `index.html`을 Chrome에서 열면 이미지 다섯 장을 한 화면에서 볼 수 있습니다. 미리보기에는 별도 서버나 패키지가 필요 없습니다.

## 문구와 디자인 수정

1. [cards.js](cards.js)에서 제목, 설명, 수치를 수정하고 UTF-8로 저장합니다. 아래 표에서 각 이미지에 쓰는 값을 찾을 수 있습니다.
2. 색상과 카드 배치는 [design.css](design.css), 배너의 SVG와 카드 구성은 [index.html](index.html)에서 수정합니다.
3. 브라우저를 새로 고쳐 글자 줄바꿈과 도형 위치를 확인합니다.

| 이미지 | cards.js 항목 |
| --- | --- |
| 메인 배너 | `repo`, `title`, `field`, `tags` |
| 핵심 성과 | `stats`, `context` |
| 문제와 기능 | `goal`, `issue`, `features` |
| 기술과 시스템 구조 | `stack`, `flows`, `bridge` |
| 실험과 의사결정 | `decision`, `steps` |

## PNG 다시 만들기

Node.js 22 이상과 Chrome을 설치하고 이 폴더에서 실행합니다. 처음 한 번만 `npm install`이 필요합니다.

```sh
npm install --no-package-lock
npm run render
```

[export.cjs](export.cjs)가 기존 [이미지 폴더](../images/)에 있는 `readme-*.png` 다섯 개를 폭 2,880px로 덮어씁니다. 변경한 원본과 PNG를 함께 커밋하면 README에 반영됩니다. 서비스 화면과 실험 그래프는 이 명령으로 바뀌지 않습니다.

- 원본은 Windows의 Noto Sans KR 가변 글꼴, Segoe UI, Arial을 사용했습니다. 다른 운영체제에서는 줄바꿈과 글자 폭이 달라질 수 있습니다.
- 한글 글꼴이 없으면 Noto Sans KR을 설치하거나 가변 글꼴 파일을 이 폴더에 `NotoSansKR-VF.ttf`로 둡니다. 다른 경로는 환경 변수 `NOTO_KR_FONT`로 지정할 수 있습니다.
- Chrome 경로를 직접 지정하려면 `CHROME_PATH`를 사용합니다. Edge를 사용하려면 `BROWSER_CHANNEL`을 `msedge`로 설정합니다.
- 아이콘은 [Lucide](https://lucide.dev/)에서 가져왔습니다. [아이콘 이용 조건](LICENSE-lucide.txt)을 참고하세요.
