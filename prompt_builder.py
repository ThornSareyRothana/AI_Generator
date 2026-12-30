"""Structured prompt builder fields, curated presets, and prompt assembler."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any

from prompt_catalog import (
    EXTRA_ART_STYLE_OPTIONS,
    EXTRA_FIELD_OPTIONS,
    EXTRA_VIDEO_FIELD_OPTIONS,
    EXTRA_VIDEO_STYLE_OPTIONS,
)

SAVED_PROMPTS_PATH = Path("outputs/saved_prompts.json")

FACE_VARIETY_MODES: dict[str, str] = {
    "auto": "Unique Face Every Run (Auto)",
    "locked": "Lock Character Face (by Face ID)",
    "off": "Off (Use Prompt Only)",
}

BODY_TYPE_OPTIONS: dict[str, str] = {
    "auto": "Auto (From Prompt)",
    "full_body": "Full Body",
    "half_body": "Half Body",
}

ART_STYLE_OPTIONS: dict[str, str] = {
    "Realistic (Photorealistic)": (
        "photorealistic photograph, ultra-detailed natural skin texture, "
        "true-to-life lighting, sharp camera focus"
    ),
    "Donghua (3D Chinese Animation)": (
        "Chinese 3D donghua CG animation style, Unreal Engine 5 cinematic render, "
        "luminous porcelain skin, flowing intricate silk details, ethereal xianxia aesthetics, "
        "ultra-crisp 3D character art"
    ),
    "Donghua 2D (Chinese Guofeng)": (
        "Chinese 2D guofeng donghua animation style, refined ink-wash linework, "
        "flowing traditional elegance, rich painterly cel shading"
    ),
    "Anime (Japanese 2D)": (
        "high-quality Japanese 2D anime illustration, crisp clean lineart, "
        "expressive detailed eyes, vibrant cel shading, modern anime key visual"
    ),
    "Studio Ghibli Anime": (
        "Studio Ghibli hand-painted anime watercolor illustration, warm nostalgic palette, "
        "soft painterly brushwork, lush atmospheric detail"
    ),
    "Makoto Shinkai Anime Style": (
        "Makoto Shinkai inspired anime key visual, radiant dramatic sky lighting, "
        "crystal-clear reflections, ultra-detailed luminous eyes and background art"
    ),
    "Korean Webtoon / Manhwa Style": (
        "modern Korean webtoon manhwa digital illustration, clean expressive lineart, "
        "soft luminous skin shading, stylized pretty features, vibrant highlights"
    ),
    "Retro 90s Cel Anime": (
        "classic 1990s retro hand-drawn cel anime style, soft VHS film grain, "
        "warm analog palette, expressive vintage anime lineart"
    ),
    "Cartoon (Western 2D)": (
        "vibrant stylized 2D cartoon illustration, expressive character design, "
        "bold clean outlines, dynamic flat shading"
    ),
    "3D Cartoon (Pixar / Disney)": (
        "3D animated movie character style, Pixar and Disney cinematic render, "
        "soft subsurface scattering, charming expressive features, crisp global illumination"
    ),
    "Semi-Realistic CG / Game Art": (
        "semi-realistic 3D digital character art, high-budget AAA game cinematic render, "
        "stylized realism, dramatic rim lighting"
    ),
    "Cinematic Film Still (35mm Movie)": (
        "authentic 35mm movie still, natural cinematic depth, subtle film grain, "
        "realistic atmospheric color grading, true-to-life expression"
    ),
    "Watercolor & Ink Illustration": (
        "delicate watercolor and fine ink illustration, translucent washes, "
        "expressive soft edges, textured cold-press paper aesthetic"
    ),
    "Oil Painting / Fine Art": (
        "classical fine art oil painting, visible expressive brushstrokes, "
        "rich chiaroscuro lighting, museum gallery canvas texture"
    ),
    "Fantasy Digital Painting": (
        "epic fantasy digital character painting, intricate ornate detail, "
        "ethereal atmospheric glow, rich painterly rendering"
    ),
    "Cyberpunk / Concept Art": (
        "high-detail digital concept art, sleek futuristic aesthetic, "
        "dramatic volumetric glow, crisp matte painting polish"
    ),
}
for _art_name, _art_desc in EXTRA_ART_STYLE_OPTIONS.items():
    ART_STYLE_OPTIONS.setdefault(_art_name, _art_desc)


def _merge_unique_options(base: list[str], extras: list[str]) -> list[str]:
    """Appends non-empty unique options from `extras` while preserving `base` order."""
    seen: set[str] = set()
    merged: list[str] = []
    for item in (*base, *extras):
        clean = (item or "").strip()
        if not clean:
            continue
        norm = re.sub(r"\s+", " ", clean.lower())
        if norm not in seen:
            seen.add(norm)
            merged.append(clean)
    return merged

BUILDER_FIELDS: list[tuple[str, str, str]] = [
    (
        "art_style",
        "Art Style",
        "Select or type style (Realistic, Donghua, Anime, Cartoon...)",
    ),
    ("nation", "Nation", "Select or type nation (Korean, Japanese, Chinese...)"),
    ("subject", "Subject", "Select or type subject (young woman, model, heroine...)"),
    (
        "face",
        "Face",
        "Select or type facial features (cute, pretty, eye shape, expression...)",
    ),
    (
        "appearance",
        "Hair & Appearance",
        "Select or type hair & look...",
    ),
    (
        "clothes",
        "Clothes",
        "Select or type outfit...",
    ),
    (
        "pose",
        "Pose",
        "Select or type pose...",
    ),
    (
        "action",
        "Action",
        "Select or type action (sitting, standing, holding, walking...)",
    ),
    (
        "background",
        "Background",
        "Select or type background...",
    ),
    (
        "lighting",
        "Lighting",
        "Select or type lighting...",
    ),
    (
        "style",
        "Camera & Finish",
        "Select or type camera & render finish...",
    ),
]

FIELD_OPTIONS: dict[str, list[str]] = {
    "art_style": list(ART_STYLE_OPTIONS.keys()),
    "nation": [
        "Korean",
        "Japanese",
        "Chinese",
        "Cambodian",
        "Thai",
        "Vietnamese",
        "Taiwanese",
        "Filipino",
        "Singaporean",
        "Indonesian",
        "Malaysian",
        "Mongolian",
        "Mixed Korean-Japanese",
        "Mixed East Asian-European",
        "French",
        "Italian",
        "Spanish",
        "British",
        "American",
        "Canadian",
        "Swedish",
        "Norwegian",
        "Russian",
        "Ukrainian",
        "Brazilian",
        "Colombian",
        "Moroccan",
        "Indian",
    ],
    "subject": [
        "young woman",
        "cute young woman",
        "elegant woman",
        "fashion model",
        "university student",
        "K-pop idol",
        "anime protagonist",
        "martial arts heroine",
        "xianxia fairy maiden",
        "dancer",
        "cafe barista",
        "traveler",
        "urban explorer",
        "streetwear model",
        "ballerina",
        "violinist",
        "artist",
        "cosplayer",
        "office professional",
        "young man",
        "handsome young man",
        "portrait subject",
    ],
    "face": [
        "heart-shaped face with high cheekbones, distinctive natural monolid eyes, slender straight nose, warm subtle smile, authentic skin texture",
        "soft round face with fuller cheeks, bright wide-set dark eyes, petite slightly upturned button nose, natural cheek dimples, warm cheerful grin",
        "sculpted angular oval face, deep-set hooded almond eyes, defined straight nose bridge, full natural brows, calm composed gaze",
        "slender diamond-shaped face, sharp upturned feline eyes, refined narrow nose, muted rose lips, confident cool expression",
        "youthful square-jawed natural face, expressive warm brown eyes with soft laugh lines, light freckles across nose bridge, genuine candid smile",
        "petite oval face with delicate chin, soft downturned puppy eyes, rounded nose tip, gentle natural flush, sweet shy closed-lip smile",
        "classic East Asian beauty with balanced oval proportions, long clear dark eyes, straight feathered eyebrows, subtle small beauty mark near cheek",
        "celestial donghua goddess face, flawless luminous jade skin, long upturned phoenix eyes, delicate crimson lip tint, serene majesty",
        "broad-cheekboned editorial high-fashion face, piercing almond eyes, crisp nose contour, fuller lower lip, poised confident eye contact",
        "sun-kissed girl-next-door face, bright hazel-brown eyes, cute nose-bridge freckles, natural unretouched skin pores, relaxed radiant smile",
        "long graceful oval face, gentle crescent laughing eyes, slim nose bridge, natural rosy lips, warm approachable glow",
        "playful youthful face, scrunched nose tip, sparkling wide eyes, prominent rosy cheeks, energetic candid grin",
        "bare-faced natural portrait face, translucent real skin with fine pores, full fluffy natural eyebrows, hydrated natural lips, steady warm gaze",
        "charming fuller-cheeked face with deep dimples, warm expressive dark eyes, slightly curved brows, gentle upturned lip corners",
        "Mediterranean sculpted face, expressive olive-green eyes, subtle aquiline nose bridge, fuller defined lips, warm natural tan skin",
        "Nordic sharp-featured face, crisp sky-blue eyes, rosy cold-kissed cheeks, fine slender nose, candid bright smile",
        "Southeast Asian warm golden-tan face, deep expressive dark brown eyes, softly sculpted cheekbones, full natural lips, serene radiant smile",
        "anime heroine expressive face, large detailed jewel-like eyes with multi-tone irises, delicate blush lines, dainty nose, bright smile",
        "soft pastel guofeng face, slender chin, graceful willow-leaf brows, bright watery eyes, delicate plum-blossom lips",
        "glamorous evening portrait face, defined cheekbone structure, subtle winged eyeliner, sculpted full lips, magnetic eye contact",
        "thoughtful quiet expression, slightly parted natural lips, soft heavy-lidded eyes glancing sideways, natural skin texture",
        "handsome clean-cut male face, chiseled square jawline, deep-set dark eyes, thick straight brows, subtle natural skin texture, calm half-smile",
        "rugged natural male face, strong cheekbones, light trimmed stubble, slightly crooked warm grin, expressive tired-kind eyes",
        "youthful prince-like anime face, clean slender jawline, luminous starry eyes, fine straight brows, gentle serene smile",
    ],
    "appearance": [
        "silky long jet-black hair cascading over shoulders, soft airy fringe",
        "silky shoulder-length dark hair, warm natural poise, soft natural makeup",
        "Korean airy see-through bangs with loose dark brown C-curl waves",
        "short sleek pastel pink bob haircut, playful modern look",
        "long flowing silver-white hair drifting in the wind, ethereal aura",
        "cute twin low braids tied with satin ribbons, wispy side-swept bangs",
        "sleek high ponytail framing clean facial contours, sporty fresh vibe",
        "classic Japanese hime-cut straight jet-black hair, glossy shine",
        "effortless wavy chestnut hair with soft layered volume",
        "warm honey-blonde loose beach waves catching the sunlight",
        "trendy pastel lavender chin-length bob with soft curtain bangs",
        "traditional Chinese high bun updo with jade hairpin and pearl tassels",
        "Cambodian sleek updo adorned with fresh white jasmine blossoms",
        "stylish dark layered wolf-cut hair with textured wispy ends",
        "rich burgundy-red soft wavy hair, luminous contrasting complexion",
        "casual messy high bun with loose romantic face-framing tendrils",
        "short neat pixie-bob haircut showing delicate neck and collarbones",
        "long glossy dark hair blowing lightly in the sea breeze",
        "blonde braided crown hairstyle with bright crisp winter accents",
        "half-up half-down silky brunette hair secured with velvet bow clip",
        "minimalist slicked-back dark hair with razor-sharp center part",
        "soft curly dark chestnut hair with natural bouncy volume",
        "twin odango space buns with trailing long black hair",
        "clean textured two-block dark hairstyle, neat groomed eyebrows",
    ],
    "clothes": [
        "tailored cream blazer over a ribbed knit top and wide-leg trousers",
        "flowy white cotton sundress with delicate lace trim",
        "chic pastel pink cropped cardigan over a pleated tennis skirt",
        "oversized cream knit sweater tucked into high-waisted denim jeans",
        "flowing embroidered white-and-cyan silk hanfu robes with jade waist ornament",
        "handwoven gold-and-emerald silk sampot and fitted traditional sabai",
        "deep crimson silk kimono with gold chrysanthemum embroidery and cream obi",
        "elegant modern ivory Vietnamese ao dai with flowing silk trousers",
        "sleek black satin slip evening dress with minimalist pearl earrings",
        "cozy beige turtleneck sweater with tailored plaid wool coat",
        "oversized minimalist streetwear hoodie, cargo trousers, and chunky sneakers",
        "matte black technical trench coat with subtle reflective accents",
        "architectural charcoal wool suit with minimalist silver jewelry",
        "breezy coral summer resort maxi dress and woven beach sandals",
        "Korean campus style navy blazer over white pleated uniform skirt",
        "delicate lavender chiffon blouse with flowing cream midi skirt",
        "ballet rehearsal wrap top in blush pink with airy tulle skirt",
        "classic Parisian Breton striped knit sweater and camel coat on shoulders",
        "emerald green velvet cocktail dress with gold chain handbag",
        "soft cream cashmere lounge cardigan with relaxed wide-leg lounge pants",
        "intricate celestial blue xianxia fairy silk dress with sheer fluttering ribbons",
        "stylish leather moto jacket over a crisp white tee and fitted skirt",
        "chunky Nordic cable-knit wool sweater with knit beanie and scarf",
        "flowy terracotta silk kaftan catching the warm breeze",
        "tailored ivory linen shirt with rolled sleeves and dark trousers",
        "cute sky-blue summer sailor-collar blouse with matching ribbon tie",
    ],
    "pose": [
        "full-body candid walking shot, turning slightly toward the camera",
        "relaxed half-body editorial portrait looking warmly into the lens",
        "intimate close-up beauty portrait focusing on expressive eyes and smile",
        "standing tall three-quarter profile looking gracefully across the scene",
        "seated casually with legs crossed and relaxed upright posture",
        "leaning gently against a railing while looking back over one shoulder",
        "resting chin lightly in one hand at a cafe table",
        "dynamic twirling motion with dress hem and hair swirling mid-air",
        "dynamic martial arts stance with silk sleeves billowing in the wind",
        "sitting gracefully on wooden steps hugging knees with soft smile",
        "looking back playfully over the shoulder while strolling forward",
        "tilting head slightly with gentle finger touching lower lip",
        "poised fashion stance with one hand tucked casually into coat pocket",
        "standing beside a window in soft side-lit three-quarter turn",
        "peaceful kneeling seated posture on traditional tatami or garden mat",
        "stretching arms overhead happily in fresh morning light",
        "candid mid-laugh reaction shot looking slightly off-camera",
        "low-angle full-body framing emphasizing tall graceful silhouette",
        "leaning softly forward toward the camera in cozy conversation pose",
        "elegant ballerina arabesque or poised studio stance",
        "crouching playfully beside blooming flowers or calm water edge",
        "relaxed reclining pose against plush cushions with calm expression",
    ],
    "action": [
        "standing gracefully",
        "sitting comfortably",
        "walking casually",
        "holding a coffee cup",
        "sipping iced matcha latte through a glass straw",
        "holding a clear umbrella in gentle drizzle",
        "holding a fresh bouquet of wildflowers",
        "holding a vintage 35mm film camera",
        "reading an open hardcover book",
        "looking thoughtfully out a sunlit window",
        "brushing windblown hair softly behind one ear",
        "leaning gently on a terrace railing",
        "dancing gracefully mid-turn",
        "holding a painted traditional silk folding fan",
        "carrying a glowing warm paper lantern at dusk",
        "gently cradling a fluffy white cat",
        "playing a classical wooden violin",
        "sketching quietly in a leather-bound notebook",
        "holding a delicate teacup with both hands",
        "holding a small hand mirror while adjusting lipstick",
        "tying back hair gently with a satin ribbon",
        "enjoying a scoop of artisanal strawberry gelato",
        "reaching a hand softly toward falling cherry blossom petals",
        "scrolling or snapping a selfie with a sleek smartphone",
    ],
    "background": [
        "sunlit Tokyo street lined with blooming pink cherry blossoms and cafe signs",
        "trendy tree-lined Seongsu-dong Seoul cafe street with warm bakery windows",
        "ancient carved sandstone gallery of Angkor Wat bathed in morning mist",
        "misty floating mountain peaks and ancient Chinese pavilion above a sea of clouds",
        "calm tropical Andaman Sea beach at sunset with crystal water reflections",
        "rain-slicked cyberpunk Shinjuku alley glowing with cyan and magenta neon signs",
        "minimalist seamless warm-grey high-fashion photography studio",
        "charming cobblestone Parisian corner cafe with wicker chairs and flower boxes",
        "quiet Kyoto autumn temple garden framed by vibrant crimson maple leaves",
        "luxury warm architectural hotel suite with sheer curtains and soft bedside lamps",
        "snow-covered Nordic pine forest and twilight fjord mountains",
        "sunlit minimalist bedroom with soft white linen and morning window light",
        "moonlit traditional Chinese lotus pond pavilion with glowing lanterns",
        "vibrant night market street glowing with warm red and amber paper lanterns",
        "scenic Bangkok rooftop terrace overlooking the glittering city skyline at blue hour",
        "colorful cliffside Positano Amalfi Coast terrace above sparkling blue sea",
        "sun-drenched Provence lavender fields stretching to distant hills",
        "lush glass botanical conservatory filled with tropical ferns and orchids",
        "historic grand European library lined with tall mahogany bookshelves",
        "tranquil bamboo grove in Arashiyama with filtered green sunlight",
        "modern bright minimalist apartment balcony filled with potted monstera and citrus trees",
        "golden coastal boardwalk overlooking crashing turquoise waves",
        "vintage train platform bathed in nostalgic pastel sunset clouds",
        "sculpted Sahara desert sand dunes under clear azure skies",
        "soft pastel sky meadow with towering summer cumulus clouds",
        "festive riverside lantern dock with floating candle boats at night",
    ],
    "lighting": [
        "golden hour warm sunlight with gentle natural rim halo",
        "soft diffused morning daylight filtering through sheer white curtains",
        "soft studio beauty Octabox key light with crisp hair rim separation",
        "warm amber sunrise rays breaking through morning mist",
        "vivid cyan and magenta neon reflections on wet surfaces",
        "crisp overcast daylight with ultra-clean even skin illumination",
        "dramatic cinematic volumetric sunbeams cutting through dust or mist",
        "warm pastel pink-and-gold sunset sky light",
        "cool blue twilight balanced with warm tungsten indoor lamp glow",
        "silvery blue moonlight paired with warm glowing paper lantern light",
        "dappled afternoon sunlight filtering through leafy tree canopy",
        "bright airy high-key beauty lighting with luminous catchlights in eyes",
        "moody chiaroscuro directional window light accentuating facial depth",
        "soft candlelit and warm fairy-light bokeh glow",
        "radiant backlit golden rim light catching loose hair strands",
        "crisp snow-reflected cool winter daylight with cozy warm cabin glow",
        "soft ring-light beauty catchlights with clean pastel studio backdrop",
        "rich dramatic theater spotlight with deep atmospheric shadows",
        "warm tungsten cafe interior light contrasted against twilight outside",
        "soft dreamy iridescent prism rainbow light flare across frame",
    ],
    "style": [
        "candid 35mm film photography, Leica M6 look, natural skin texture, shallow depth of field",
        "high-end editorial beauty studio photography, 85mm f/1.4 razor-sharp focus",
        "cinematic movie still, anamorphic lens bokeh, rich atmospheric color grading",
        "Unreal Engine 5 8K cinematic 3D render, global illumination, subsurface scattering",
        "modern anime key visual illustration, crisp clean linework and radiant highlights",
        "National Geographic editorial portrait, ultra-detailed authentic texture",
        "Kodak Portra 400 analog film grain, 50mm f/1.8 warm lifelike skin tones",
        "medium format Hasselblad photography, ultra-crisp 8K studio clarity",
        "Fujifilm X-T5 Classic Chrome film simulation, crisp natural street colors",
        "Sony A7R V 85mm f/1.2 GM ultra-creamy background bokeh beauty portrait",
        "dreamy pro-mist filter soft highlight halation, romantic film glow",
        "Vogue Asia luxury fashion editorial spread, clean composition, crisp texture",
        "IMAX 70mm film look, expansive rich dynamic range, true-to-life detail",
        "Studio Ghibli hand-painted watercolor aesthetic, warm vibrant nostalgic palette",
        "polished 3D stylized CG character art, smooth velvety shading, crisp rim lights",
        "nostalgic 1990s film camera flash portrait, candid analog charm",
        "fine art 135mm f/1.8 telephoto portrait, ultra-smooth background separation",
        "clean minimalist commercial lookbook photography, natural soft shadows",
        "Japanese magazine Vivi/Non-no soft airy pastel portrait photography",
        "epic digital concept painting with fine brushwork and crisp rim highlights",
    ],
}
for _field_key, _extra_opts in EXTRA_FIELD_OPTIONS.items():
    if _field_key in FIELD_OPTIONS:
        FIELD_OPTIONS[_field_key] = _merge_unique_options(
            FIELD_OPTIONS[_field_key], _extra_opts
        )
FIELD_OPTIONS["art_style"] = list(ART_STYLE_OPTIONS.keys())

PROMPT_PRESETS: list[dict[str, str]] = [
    {
        "name": "Seoul Golden Hour Street",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Korean",
        "subject": "cute young woman",
        "face": "heart-shaped face with high cheekbones, distinctive natural monolid eyes, slender straight nose, warm subtle smile, authentic skin texture",
        "appearance": "Korean airy see-through bangs with loose dark brown C-curl waves",
        "clothes": "tailored cream blazer over a ribbed knit top and wide-leg trousers",
        "pose": "full-body candid walking shot, turning slightly toward the camera",
        "action": "holding a coffee cup",
        "background": "trendy tree-lined Seongsu-dong Seoul cafe street with warm bakery windows",
        "lighting": "golden hour warm sunlight with gentle natural rim halo",
        "style": "candid 35mm film photography, Leica M6 look, natural skin texture, shallow depth of field",
    },
    {
        "name": "Celestial Donghua Xianxia",
        "art_style": "Donghua (3D Chinese Animation)",
        "nation": "Chinese",
        "subject": "martial arts heroine",
        "face": "celestial donghua goddess face, flawless luminous jade skin, long upturned phoenix eyes, delicate crimson lip tint, serene majesty",
        "appearance": "long flowing silver-white hair drifting in the wind, ethereal aura",
        "clothes": "flowing embroidered white-and-cyan silk hanfu robes with jade waist ornament",
        "pose": "dynamic martial arts stance with silk sleeves billowing in the wind",
        "action": "standing gracefully",
        "background": "misty floating mountain peaks and ancient Chinese pavilion above a sea of clouds",
        "lighting": "dramatic cinematic volumetric sunbeams cutting through dust or mist",
        "style": "Unreal Engine 5 8K cinematic 3D render, global illumination, subsurface scattering",
    },
    {
        "name": "Angkor Sunrise Silk Elegance",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Cambodian",
        "subject": "elegant woman",
        "face": "Southeast Asian warm golden-tan face, deep expressive dark brown eyes, softly sculpted cheekbones, full natural lips, serene radiant smile",
        "appearance": "Cambodian sleek updo adorned with fresh white jasmine blossoms",
        "clothes": "handwoven gold-and-emerald silk sampot and fitted traditional sabai",
        "pose": "standing tall three-quarter profile looking gracefully across the scene",
        "action": "holding a fresh bouquet of wildflowers",
        "background": "ancient carved sandstone gallery of Angkor Wat bathed in morning mist",
        "lighting": "warm amber sunrise rays breaking through morning mist",
        "style": "National Geographic editorial portrait, ultra-detailed authentic texture",
    },
    {
        "name": "Tokyo Dusk Anime Key Visual",
        "art_style": "Anime (Japanese 2D)",
        "nation": "Japanese",
        "subject": "anime protagonist",
        "face": "anime heroine expressive face, large detailed jewel-like eyes with multi-tone irises, delicate blush lines, dainty nose, bright smile",
        "appearance": "short tousled dark hair, wispy bangs catching evening breeze",
        "clothes": "oversized minimalist streetwear hoodie, cargo trousers, and chunky sneakers",
        "pose": "leaning gently against a railing while looking back over one shoulder",
        "action": "leaning gently on a terrace railing",
        "background": "sunlit Tokyo street lined with blooming pink cherry blossoms and cafe signs",
        "lighting": "warm pastel pink-and-gold sunset sky light",
        "style": "modern anime key visual illustration, crisp clean linework and radiant highlights",
    },
    {
        "name": "Kyoto Sweet Cafe Portrait",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Japanese",
        "subject": "university student",
        "face": "soft round face with fuller cheeks, bright wide-set dark eyes, petite slightly upturned button nose, natural cheek dimples, warm cheerful grin",
        "appearance": "classic Japanese hime-cut straight jet-black hair, glossy shine",
        "clothes": "chic pastel pink cropped cardigan over a pleated tennis skirt",
        "pose": "resting chin lightly in one hand at a cafe table",
        "action": "sipping iced matcha latte through a glass straw",
        "background": "charming cobblestone Parisian corner cafe with wicker chairs and flower boxes",
        "lighting": "soft diffused morning daylight filtering through sheer white curtains",
        "style": "Japanese magazine Vivi/Non-no soft airy pastel portrait photography",
    },
    {
        "name": "Tokyo Neon Rain Cyberpunk",
        "art_style": "Cyberpunk / Concept Art",
        "nation": "Japanese",
        "subject": "urban explorer",
        "face": "slender diamond-shaped face, sharp upturned feline eyes, refined narrow nose, muted rose lips, confident cool expression",
        "appearance": "short sleek pastel pink bob haircut, playful modern look",
        "clothes": "matte black technical trench coat with subtle reflective accents",
        "pose": "low-angle full-body framing emphasizing tall graceful silhouette",
        "action": "holding a clear umbrella in gentle drizzle",
        "background": "rain-slicked cyberpunk Shinjuku alley glowing with cyan and magenta neon signs",
        "lighting": "vivid cyan and magenta neon reflections on wet surfaces",
        "style": "cinematic movie still, anamorphic lens bokeh, rich atmospheric color grading",
    },
    {
        "name": "Parisian Cafe Morning",
        "art_style": "Realistic (Photorealistic)",
        "nation": "French",
        "subject": "young woman",
        "face": "youthful square-jawed natural face, expressive warm brown eyes with soft laugh lines, light freckles across nose bridge, genuine candid smile",
        "appearance": "effortless wavy chestnut hair with soft layered volume",
        "clothes": "classic Parisian Breton striped knit sweater and camel coat on shoulders",
        "pose": "seated casually with legs crossed and relaxed upright posture",
        "action": "sitting comfortably",
        "background": "charming cobblestone Parisian corner cafe with wicker chairs and flower boxes",
        "lighting": "crisp overcast daylight with ultra-clean even skin illumination",
        "style": "Kodak Portra 400 analog film grain, 50mm f/1.8 warm lifelike skin tones",
    },
    {
        "name": "Amalfi Coast Summer Breeze",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Italian",
        "subject": "traveler",
        "face": "Mediterranean sculpted face, expressive olive-green eyes, subtle aquiline nose bridge, fuller defined lips, warm natural tan skin",
        "appearance": "warm honey-blonde loose beach waves catching the sunlight",
        "clothes": "flowy white cotton sundress with delicate lace trim",
        "pose": "leaning gently against a railing while looking back over one shoulder",
        "action": "brushing windblown hair softly behind one ear",
        "background": "colorful cliffside Positano Amalfi Coast terrace above sparkling blue sea",
        "lighting": "bright airy high-key beauty lighting with luminous catchlights in eyes",
        "style": "Sony A7R V 85mm f/1.2 GM ultra-creamy background bokeh beauty portrait",
    },
    {
        "name": "Minimalist Vogue Studio",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Korean",
        "subject": "fashion model",
        "face": "broad-cheekboned editorial high-fashion face, piercing almond eyes, crisp nose contour, fuller lower lip, poised confident eye contact",
        "appearance": "minimalist slicked-back dark hair with razor-sharp center part",
        "clothes": "architectural charcoal wool suit with minimalist silver jewelry",
        "pose": "poised fashion stance with one hand tucked casually into coat pocket",
        "action": "standing gracefully",
        "background": "minimalist seamless warm-grey high-fashion photography studio",
        "lighting": "soft studio beauty Octabox key light with crisp hair rim separation",
        "style": "medium format Hasselblad photography, ultra-crisp 8K studio clarity",
    },
    {
        "name": "Kyoto Autumn Kimono",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Japanese",
        "subject": "young woman",
        "face": "petite oval face with delicate chin, soft downturned puppy eyes, rounded nose tip, gentle natural flush, sweet shy closed-lip smile",
        "appearance": "half-up half-down silky brunette hair secured with velvet bow clip",
        "clothes": "deep crimson silk kimono with gold chrysanthemum embroidery and cream obi",
        "pose": "full-body candid walking shot, turning slightly toward the camera",
        "action": "walking casually",
        "background": "quiet Kyoto autumn temple garden framed by vibrant crimson maple leaves",
        "lighting": "dappled afternoon sunlight filtering through leafy tree canopy",
        "style": "fine art 135mm f/1.8 telephoto portrait, ultra-smooth background separation",
    },
    {
        "name": "Thai Tropical Sunset Beach",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Thai",
        "subject": "young woman",
        "face": "long graceful oval face, gentle crescent laughing eyes, slim nose bridge, natural rosy lips, warm approachable glow",
        "appearance": "long glossy dark hair blowing lightly in the sea breeze",
        "clothes": "breezy coral summer resort maxi dress and woven beach sandals",
        "pose": "looking back playfully over the shoulder while strolling forward",
        "action": "walking casually",
        "background": "calm tropical Andaman Sea beach at sunset with crystal water reflections",
        "lighting": "warm pastel pink-and-gold sunset sky light",
        "style": "candid 35mm film photography, Leica M6 look, natural skin texture, shallow depth of field",
    },
    {
        "name": "Nordic Winter Cabin",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Norwegian",
        "subject": "traveler",
        "face": "Nordic sharp-featured face, crisp sky-blue eyes, rosy cold-kissed cheeks, fine slender nose, candid bright smile",
        "appearance": "blonde braided crown hairstyle with bright crisp winter accents",
        "clothes": "chunky Nordic cable-knit wool sweater with knit beanie and scarf",
        "pose": "relaxed half-body editorial portrait looking warmly into the lens",
        "action": "holding a delicate teacup with both hands",
        "background": "snow-covered Nordic pine forest and twilight fjord mountains",
        "lighting": "cool blue twilight balanced with warm tungsten indoor lamp glow",
        "style": "dreamy pro-mist filter soft highlight halation, romantic film glow",
    },
    {
        "name": "Bangkok Rooftop Dusk",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Thai",
        "subject": "portrait subject",
        "face": "glamorous evening portrait face, defined cheekbone structure, subtle winged eyeliner, sculpted full lips, magnetic eye contact",
        "appearance": "silky shoulder-length dark hair, warm natural poise, soft natural makeup",
        "clothes": "tailored ivory linen shirt with rolled sleeves and dark trousers",
        "pose": "leaning gently against a railing while looking back over one shoulder",
        "action": "holding a vintage 35mm film camera",
        "background": "scenic Bangkok rooftop terrace overlooking the glittering city skyline at blue hour",
        "lighting": "warm tungsten cafe interior light contrasted against twilight outside",
        "style": "cinematic movie still, anamorphic lens bokeh, rich atmospheric color grading",
    },
    {
        "name": "Moonlit Lotus Guofeng",
        "art_style": "Donghua 2D (Chinese Guofeng)",
        "nation": "Chinese",
        "subject": "xianxia fairy maiden",
        "face": "soft pastel guofeng face, slender chin, graceful willow-leaf brows, bright watery eyes, delicate plum-blossom lips",
        "appearance": "traditional Chinese high bun updo with jade hairpin and pearl tassels",
        "clothes": "intricate celestial blue xianxia fairy silk dress with sheer fluttering ribbons",
        "pose": "dynamic twirling motion with dress hem and hair swirling mid-air",
        "action": "holding a painted traditional silk folding fan",
        "background": "moonlit traditional Chinese lotus pond pavilion with glowing lanterns",
        "lighting": "silvery blue moonlight paired with warm glowing paper lantern light",
        "style": "Korean webtoon and guofeng painterly digital finish, delicate luminous glow",
    },
    {
        "name": "Desert Mirage Editorial",
        "art_style": "Realistic (Photorealistic)",
        "nation": "Moroccan",
        "subject": "fashion model",
        "face": "sun-kissed girl-next-door face, bright hazel-brown eyes, cute nose-bridge freckles, natural unretouched skin pores, relaxed radiant smile",
        "appearance": "soft curly dark chestnut hair with natural bouncy volume",
        "clothes": "flowy terracotta silk kaftan catching the warm breeze",
        "pose": "dynamic twirling motion with dress hem and hair swirling mid-air",
        "action": "dancing gracefully mid-turn",
        "background": "sculpted Sahara desert sand dunes under clear azure skies",
        "lighting": "radiant backlit golden rim light catching loose hair strands",
        "style": "Vogue Asia luxury fashion editorial spread, clean composition, crisp texture",
    },
    {
        "name": "Kyoto Ghibli Afternoon",
        "art_style": "Studio Ghibli Anime",
        "nation": "Japanese",
        "subject": "university student",
        "face": "playful youthful face, scrunched nose tip, sparkling wide eyes, prominent rosy cheeks, energetic candid grin",
        "appearance": "casual messy high bun with loose romantic face-framing tendrils",
        "clothes": "cute sky-blue summer sailor-collar blouse with matching ribbon tie",
        "pose": "sitting gracefully on wooden steps hugging knees with soft smile",
        "action": "reading an open hardcover book",
        "background": "soft pastel sky meadow with towering summer cumulus clouds",
        "lighting": "bright airy high-key beauty lighting with luminous catchlights in eyes",
        "style": "Studio Ghibli hand-painted watercolor aesthetic, warm vibrant nostalgic palette",
    },
]


def pick_random_preset(exclude_name: str | None = None) -> dict[str, str]:
    """Selects a random preset from PROMPT_PRESETS, avoiding immediate repeats."""
    candidates = [p for p in PROMPT_PRESETS if p["name"] != exclude_name]
    if not candidates:
        candidates = PROMPT_PRESETS
    return dict(random.choice(candidates))


_CLOTHES_NO_WEAR_PREFIXES: tuple[str, ...] = (
    "wearing ",
    "dressed in ",
    "in a ",
    "in an ",
    "without ",
    "no ",
    "bare ",
    "bare-",
    "unclothed",
    "nude",
    "topless",
    "shirtless",
)

_BG_PREPOSITION_PREFIXES: tuple[str, ...] = (
    "in ",
    "on ",
    "at ",
    "under ",
    "by ",
    "near ",
    "inside ",
    "outside ",
    "beside ",
    "along ",
    "against ",
    "overlooking ",
    "amid ",
    "beneath ",
    "above ",
)

_POSTURE_GROUPS: dict[str, tuple[str, ...]] = {
    "standing": ("standing", "stance", "upright", "leaning against"),
    "sitting": ("sitting", "seated", "perched", "cross-legged"),
    "walking": ("walking", "strolling", "striding", "running", "jogging", "stepping"),
    "lying": ("lying", "reclining", "lounging", "resting on"),
    "kneeling": ("kneeling", "crouching", "squatting"),
}

_NON_PHOTOREAL_STYLE_TOKENS: tuple[str, ...] = (
    "anime",
    "donghua",
    "guofeng",
    "webtoon",
    "manhwa",
    "cartoon",
    "pixar",
    "disney",
    "ghibli",
    "shinkai",
    "watercolor",
    "oil painting",
    "painting",
    "illustration",
    "drawing",
    "sketch",
    "pixel art",
    "claymation",
    "diorama",
    "doll",
    "3d",
    "cgi",
    "render",
    "comic",
    "manga",
    "woodblock",
    "ukiyo-e",
    "print",
    "origami",
    "mosaic",
    "stained glass",
    "embroidery",
    "collage",
    "poster",
    "concept art",
    "gouache",
    "pastel chalk",
    "kintsugi",
    "cel",
    "needlecraft",
    "fine-line",
    "ink art",
)

_PHOTOREAL_ART_STYLES: set[str] = {
    name
    for name, desc in ART_STYLE_OPTIONS.items()
    if any(
        tok in f"{name} {desc}".lower()
        for tok in ("photorealistic", "photograph", "film still", "movie still", "cinema still", "polaroid", "photo")
    )
    and not any(tok in f"{name} {desc}".lower() for tok in _NON_PHOTOREAL_STYLE_TOKENS)
} | {
    "Realistic (Photorealistic)",
    "Cinematic Film Still (35mm Movie)",
}

_CGI_OR_STYLIZED_MARKERS: tuple[str, ...] = (
    "unreal engine",
    "3d render",
    "cgi",
    "cel shading",
    "anime",
    "donghua",
    "watercolor",
    "oil painting",
    "cartoon",
)

_CAMERA_PHOTO_MARKERS: tuple[str, ...] = (
    "leica",
    "hasselblad",
    "35mm film photography",
    "candid 35mm",
    "polaroid",
    "kodak",
    "dslr",
)

_STYLIZED_PROMPT_MARKERS: tuple[str, ...] = (
    "anime",
    "donghua",
    "guofeng",
    "webtoon",
    "manhwa",
    "cartoon",
    "pixar",
    "disney",
    "ghibli",
    "shinkai",
    "watercolor",
    "oil painting",
    "ink illustration",
    "digital painting",
    "2d illustration",
    "cel shading",
    "cel-shaded",
    "cel anime",
    "claymation",
    "pixel art",
    "game art",
    "pencil sketch",
    "3d animated",
    "3d render",
)

_FEMALE_HUMAN_RE = re.compile(
    r"\b("
    r"woman|women|girl|girls|lady|ladies|female|maiden|heroine|actress|queen|"
    r"princess|ballerina|bride|sister|mother|mom|daughter|goddess|geisha|"
    r"schoolgirl|waitress|witch|girlfriend|wife|she|her|herself"
    r")\b",
    re.IGNORECASE,
)

_MALE_HUMAN_RE = re.compile(
    r"\b("
    r"man|men|boy|boys|male|gentleman|guy|guys|hero|actor|king|prince|groom|"
    r"brother|father|dad|son|businessman|waiter|monk|wizard|boyfriend|husband|"
    r"fisherman|he|him|himself"
    r")\b",
    re.IGNORECASE,
)

_NEUTRAL_HUMAN_RE = re.compile(
    r"\b("
    r"person|people|human|humans|traveler|traveller|student|barista|dancer|"
    r"fashion model|portrait subject|influencer|idol|musician|singer|chef|"
    r"artist|photographer|skater|athlete|knight|samurai|warrior|child|kid|"
    r"teen|teenager|adult|elder|couple|cosplayer|streamer|pilot|astronaut|"
    r"doctor|scientist|soldier|detective|professor|teacher|writer|painter|"
    r"baker|farmer|driver|runner|hiker|cyclist|violinist|pianist|guitarist|"
    r"surfer|model|character"
    r")\b",
    re.IGNORECASE,
)

_NON_HUMAN_SUBJECT_RE = re.compile(
    r"\b("
    r"cat|cats|kitten|dog|dogs|puppy|retriever|corgi|shiba|wolf|fox|bear|lion|"
    r"tiger|bird|eagle|owl|horse|deer|rabbit|bunny|panda|dolphin|whale|dragon|"
    r"robot|mecha|android|cyborg|car|cars|motorcycle|train|airplane|spaceship|"
    r"building|architecture|skyline|landscape|mountain|mountains|ocean waves|"
    r"waterfall|forest|candle flame|latte art|still life|flower vase|bouquet|"
    r"food|burger|ramen|sushi|cake|pavilion scene"
    r")\b",
    re.IGNORECASE,
)

_FEMALE_WARDROBE_HINT_RE = re.compile(
    r"\b(sundress|gown|maxi dress|summer dress|mini skirt|pleated skirt|hanfu|kimono|cheongsam|sari|ao dai|lipstick|eyeliner|blouse|hairpin)\b",
    re.IGNORECASE,
)

_FEMALE_FACE_SHAPES: tuple[str, ...] = (
    "round apple-cheeked face with a soft short chin",
    "angular diamond face with high sculpted cheekbones",
    "narrow oblong face with a slender tapered jaw",
    "heart-shaped face with a gentle forehead and pointed chin",
    "editorial square-jawed face with wide defined cheekbones",
    "soft oval face with fuller lower cheeks and a delicate chin",
    "compact petite face with slightly wider mid-face structure",
    "sculpted triangular face with a crisp defined jawline",
    "warm pear-shaped face with softly rounded lower cheeks",
    "broad-cheekboned athletic face with a balanced tapered chin",
    "graceful elongated oval face with subtle sculpted cheekbones",
    "youthful soft-contoured face with gentle cheek fullness",
)

_MALE_FACE_SHAPES: tuple[str, ...] = (
    "strong square-jawed face with broad angular cheekbones",
    "long rectangular face with a chiseled prominent chin",
    "balanced oval face with a defined brow ridge",
    "lean diamond face with high cheekbones and sculpted hollows",
    "round approachable face with a softer natural jawline",
    "narrow oblong face with a slender angular jaw",
    "broad-browed rugged face with a distinct strong chin",
    "sculpted triangular face with a clean tapered jawline",
)

_NEUTRAL_FACE_SHAPES: tuple[str, ...] = (
    "angular diamond face with high sculpted cheekbones",
    "soft rounded face with warm natural cheek fullness",
    "elongated oval face with a slender balanced jawline",
    "defined square-jawed face with broad cheekbone structure",
    "heart-shaped face with a crisp tapered chin",
    "narrow oblong face with distinct sculptural bone structure",
    "compact expressive face with balanced cheekbones",
    "sculpted triangular face with a clean natural jawline",
)

_EYE_GEOMETRIES: tuple[str, ...] = (
    "clean monolid eyes with a subtle upward outer tilt",
    "deep-set hooded eyes with a calm thoughtful gaze",
    "wide-set rounded doe eyes with a crisp upper crease",
    "narrow feline upturned almond eyes",
    "soft downturned puppy eyes with gentle outer corners",
    "close-set sharp horizontal almond eyes",
    "wide-spaced bright eyes with distinct double eyelids",
    "heavy-lidded relaxed almond eyes with natural lower lid fullness",
    "expressive crescent-shaped eyes with fine natural smile creases",
    "lightly hooded elongated eyes with subtle natural asymmetry",
)

_NOSE_SHAPES: tuple[str, ...] = (
    "petite low-bridge button nose with a rounded tip",
    "straight classic high-bridge nose with a refined tip",
    "subtle aquiline nose bridge with sculpted contours",
    "slightly upturned ski-slope nose with a delicate tip",
    "natural broad-bridged nose with authentic proportions",
    "slender narrow nose with a crisp straight bridge",
    "softly rounded nose tip with a gentle bridge",
    "defined prominent nose bridge with clean angular lines",
)

_BROW_SHAPES: tuple[str, ...] = (
    "straight natural feathery eyebrows",
    "high arched slender sculpted eyebrows",
    "thick untamed natural eyebrows",
    "softly curved medium natural eyebrows",
    "flat minimalist editorial eyebrows",
    "gently angled tapered eyebrows",
)

_LIP_SHAPES: tuple[str, ...] = (
    "defined Cupid's-bow lips with balanced proportions",
    "full pillowy lower lip with a softer upper lip",
    "delicate narrow natural lips",
    "wide expressive mouth with softly upturned corners",
    "medium heart-shaped natural matte lips",
    "plump sculpted lips with a crisp natural lip border",
)

_PHOTOREAL_SKIN_TRAITS: tuple[str, ...] = (
    "a tiny beauty mark on the left cheek and visible natural skin pores",
    "faint sun-kissed freckles across the nose bridge and realistic skin texture",
    "a subtle cheek dimple and unretouched natural skin micro-texture",
    "a small mole just below the right eye and authentic skin grain",
    "natural slight under-eye fullness and unretouched realistic pores",
    "fine natural laugh crinkles at the eye corners and real skin sheen",
    "a faint chin dimple and realistic unretouched complexion",
    "subtle natural facial asymmetry and crisp real skin texture",
    "a delicate beauty mark beside the corner of the mouth and real skin pores",
    "natural faint cheek flush with realistic matte skin grain",
)

_STYLIZED_TRAITS: tuple[str, ...] = (
    "a tiny beauty mark near the cheek",
    "light freckles scattered across the nose bridge",
    "a subtle playful cheek dimple",
    "a small mole below the right eye",
    "distinctive individual facial proportions",
    "a memorable unique character silhouette",
    "distinctive expressive brow-and-eye spacing",
    "delicate individual jawline proportions",
)

_FALLBACK_INDIVIDUALITY_CUES: tuple[str, ...] = (
    "distinct individual craniofacial proportions",
    "unique non-generic natural facial geometry",
    "distinctive natural brow-to-jaw bone structure",
    "authentic one-of-a-kind individual likeness",
    "natural subtle facial asymmetry of a real individual",
    "distinctive unique facial proportioning",
)

_AXIS_EXISTING_PATTERNS: dict[str, re.Pattern[str]] = {
    "shape": re.compile(
        r"\b(oval face|round face|heart-shaped|square[- ]jaw|diamond face|oblong face|"
        r"narrow face|petite face|angular face|v-line|cheekbone|cheekbones|jawline|"
        r"apple-cheeked|pear-shaped|triangular face|broad-cheekboned|pointed chin|tapered chin)\b",
        re.IGNORECASE,
    ),
    "eyes": re.compile(
        r"\b(monolid|hooded eye|downturned|upturned|wide-set|close-set|wide-spaced|"
        r"almond eye|doe eye|feline eye|cat-like eye|deep-set|puppy eye|crescent|"
        r"heavy-lidded|narrow eye|rounded eye|double eyelid|asymmetrical eye)\b",
        re.IGNORECASE,
    ),
    "nose": re.compile(
        r"\b(nose|nostril|aquiline|button nose|ski-slope|nose bridge|nose tip)\b",
        re.IGNORECASE,
    ),
    "brows": re.compile(r"\b(eyebrow|eyebrows|brows|brow ridge|willow-leaf brows)\b", re.IGNORECASE),
    "lips": re.compile(r"\b(lips|lower lip|upper lip|cupid'?s[- ]bow|pouty lip|plump lip)\b", re.IGNORECASE),
    "trait": re.compile(
        r"\b(freckle|freckles|mole|beauty mark|dimple|dimples|scar|skin pores|"
        r"unretouched|asymmetry|laugh line|laugh crinkle|wrinkle|beard|stubble|mustache)\b",
        re.IGNORECASE,
    ),
}

_DAY_LIGHTING_RE = re.compile(
    r"\b(morning window|morning daylight|bright noon|midday|afternoon sunlight|bright airy high-key daylight|overcast daylight)\b",
    re.IGNORECASE,
)
_NIGHT_SCENE_RE = re.compile(
    r"\b(midnight|moonlit|moonlight|starry night|nighttime|night market|night sky|late night)\b",
    re.IGNORECASE,
)


def derive_face_seed(base_seed: int, variation_index: int = 0) -> int:
    """Derives an uncorrelated deterministic 31-bit face identity seed."""
    payload = f"face-identity-v1:{int(base_seed)}:{int(variation_index)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, "big") % (2**31 - 1)
    return val if val > 0 else 1


def is_stylized_prompt(prompt: str, art_style: str = "") -> bool:
    """Returns True when the prompt or art style targets non-photorealistic art."""
    if art_style and art_style in ART_STYLE_OPTIONS and art_style not in _PHOTOREAL_ART_STYLES:
        return True
    haystack = f"{art_style or ''} {prompt or ''}".lower()
    return any(marker in haystack for marker in _STYLIZED_PROMPT_MARKERS)


def detect_human_subject_gender(prompt: str) -> str | None:
    """Detects whether a prompt depicts a human subject ('female'|'male'|'neutral') or None."""
    text = (prompt or "").strip()
    if not text:
        return None

    has_female = bool(_FEMALE_HUMAN_RE.search(text))
    has_male = bool(_MALE_HUMAN_RE.search(text))
    if has_female and has_male:
        return "neutral"
    if has_female:
        return "female"
    if has_male:
        return "male"

    has_neutral = bool(_NEUTRAL_HUMAN_RE.search(text))
    if has_neutral:
        if _FEMALE_WARDROBE_HINT_RE.search(text):
            return "female"
        return "neutral"

    # Generic portrait/face cues count as human only if no non-human subject is named
    if not _NON_HUMAN_SUBJECT_RE.search(text) and re.search(
        r"\b(portrait|selfie|headshot|smiling|cheekbones|eyebrows|lips|face)\b",
        text,
        re.IGNORECASE,
    ):
        if _FEMALE_WARDROBE_HINT_RE.search(text):
            return "female"
        return "neutral"

    return None


def build_unique_face_descriptor(
    face_seed: int,
    *,
    gender: str = "female",
    existing_prompt: str = "",
    stylized: bool = False,
    compact: bool = False,
) -> str:
    """Generates a deterministic, anatomically concrete facial profile to prevent cloned faces.

    Respects any facial traits already specified by the user in `existing_prompt` so it
    diversifies identity without contradicting user intent.
    """
    rng = random.Random(int(face_seed))

    if gender == "male":
        shape_pool = _MALE_FACE_SHAPES
    elif gender == "female":
        shape_pool = _FEMALE_FACE_SHAPES
    else:
        shape_pool = _NEUTRAL_FACE_SHAPES

    trait_pool = _STYLIZED_TRAITS if stylized else _PHOTOREAL_SKIN_TRAITS

    sampled: dict[str, str] = {
        "shape": rng.choice(shape_pool),
        "eyes": rng.choice(_EYE_GEOMETRIES),
        "nose": rng.choice(_NOSE_SHAPES),
        "brows": rng.choice(_BROW_SHAPES),
        "lips": rng.choice(_LIP_SHAPES),
        "trait": rng.choice(trait_pool),
    }
    fallback_cue = rng.choice(_FALLBACK_INDIVIDUALITY_CUES)

    prompt_text = existing_prompt or ""
    axis_order = ("shape", "eyes", "nose", "trait") if compact else (
        "shape",
        "eyes",
        "nose",
        "brows",
        "lips",
        "trait",
    )

    chosen: list[str] = []
    for axis in axis_order:
        if not _AXIS_EXISTING_PATTERNS[axis].search(prompt_text):
            chosen.append(sampled[axis])

    # If the user already specified most axes (e.g., via a detailed Face preset),
    # fill in any remaining unspecified secondary axes or a subtle non-conflicting cue.
    if len(chosen) < 2 and compact:
        for axis in ("brows", "lips"):
            if not _AXIS_EXISTING_PATTERNS[axis].search(prompt_text):
                chosen.append(sampled[axis])
                if len(chosen) >= 2:
                    break

    if not chosen:
        chosen.append(fallback_cue)
    elif len(chosen) == 1:
        chosen.append(fallback_cue)

    return ", ".join(chosen)


def apply_face_diversity_to_prompt(
    prompt: str,
    *,
    face_seed: int,
    mode: str = "auto",
    model_key: str = "z-image-turbo-4bit",
    art_style: str = "",
    force_human: bool = False,
) -> str:
    """Injects a deterministic unique facial profile into human prompts when enabled."""
    clean = (prompt or "").strip()
    if not clean or mode == "off":
        return clean
    if mode not in FACE_VARIETY_MODES:
        raise ValueError(
            f"Unknown face variety mode {mode!r}. Valid options: {list(FACE_VARIETY_MODES.keys())}"
        )

    gender = detect_human_subject_gender(clean)
    if gender is None:
        if not force_human:
            return clean
        gender = "neutral"

    stylized = is_stylized_prompt(clean, art_style=art_style)
    is_clip = model_key == "dreamshaper-8"
    descriptor = build_unique_face_descriptor(
        face_seed,
        gender=gender,
        existing_prompt=clean,
        stylized=stylized,
        compact=is_clip,
    )
    if not descriptor:
        return clean

    if is_clip:
        parts = [p.strip() for p in clean.split(",") if p.strip()]
        if len(parts) <= 2:
            return f"{clean.rstrip(', ')}, {descriptor}"
        return ", ".join([*parts[:2], descriptor, *parts[2:]])

    # For LLM/T5/UMT5 models (Z-Image Turbo, FLUX.1, Wan 2.2), inject right after Sentence 1
    # so Subject + Action keep top attention while facial geometry locks in early.
    face_sentence = f"Distinct individual facial features: {descriptor}."
    period_match = re.search(r"\.\s+", clean)
    if period_match:
        split_at = period_match.end()
        lead = clean[:split_at].rstrip()
        rest = clean[split_at:].lstrip()
        return f"{lead} {face_sentence} {rest}".strip()

    if clean.endswith("."):
        return f"{clean} {face_sentence}"
    return f"{clean}. {face_sentence}"


_HALF_BODY_CONFLICT_RE = re.compile(
    r"\b("
    r"half[- ]body|waist[- ]up|upper[- ]body|bust shot|headshot|"
    r"medium close[- ]up|extreme close[- ]up|close[- ]up portrait|close[- ]up"
    r")\b",
    re.IGNORECASE,
)

_FULL_BODY_CONFLICT_RE = re.compile(
    r"\b("
    r"full[- ]body|head[- ]to[- ]toe|full[- ]length|entire body|standing head to toe"
    r")\b",
    re.IGNORECASE,
)


def apply_body_type_to_prompt(
    prompt: str,
    body_type: str = "auto",
    *,
    model_key: str = "z-image-turbo-4bit",
) -> str:
    """Enforces Full Body or Half Body framing at the front of a prompt and clears conflicting cues."""
    clean = (prompt or "").strip()
    if not clean or body_type == "auto":
        return clean
    if body_type not in BODY_TYPE_OPTIONS:
        raise ValueError(
            f"Unknown body_type {body_type!r}. Valid options: {list(BODY_TYPE_OPTIONS.keys())}"
        )

    if body_type == "full_body":
        cleaned = _HALF_BODY_CONFLICT_RE.sub("", clean)
    else:
        cleaned = _FULL_BODY_CONFLICT_RE.sub("", clean)

    # Clean up extra whitespace or stray commas created by removing conflicting words
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,")
    cleaned = re.sub(r"\s+([.,!?])", r"\1", cleaned)
    if not cleaned:
        cleaned = clean

    is_clip = model_key == "dreamshaper-8"
    if body_type == "full_body":
        if is_clip:
            return (
                f"full body wide shot, head to toe, entire standing figure visible including legs and footwear, "
                f"{cleaned}"
            )
        return (
            "Full-body wide shot from head to toe showing the entire figure including legs and footwear, "
            f"with clear framing space above head and below feet. {cleaned}"
        )

    if is_clip:
        return f"half body portrait, waist up medium shot, upper body framing, {cleaned}"
    return (
        "Half-body medium portrait shot framed from the waist up, "
        f"showing clear facial detail and upper-body outfit. {cleaned}"
    )


def _format_clothes_clause(clothes: str) -> str:
    clean = (clothes or "").strip().strip(",")
    if not clean:
        return ""
    low = clean.lower()
    if any(low.startswith(prefix) for prefix in _CLOTHES_NO_WEAR_PREFIXES):
        return clean
    return f"wearing {clean}"


def _format_background_clause(background: str) -> str:
    clean = (background or "").strip().strip(",")
    if not clean:
        return ""
    low = clean.lower()
    if any(low.startswith(prefix) for prefix in _BG_PREPOSITION_PREFIXES):
        return clean
    return f"in {clean}"


def _detect_posture_group(text: str) -> str | None:
    low = (text or "").lower()
    if not low:
        return None
    for group, keywords in _POSTURE_GROUPS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in keywords):
            return group
    return None


def _split_art_style(art_style: str) -> tuple[str, str]:
    """Splits an Art Style option into (lead_medium, remaining_finish_details)."""
    expanded = ART_STYLE_OPTIONS.get(art_style, art_style).strip().strip(",")
    if not expanded:
        return "", ""
    if "," not in expanded:
        return expanded, ""
    lead, rest = expanded.split(",", 1)
    return lead.strip(), rest.strip()


def _with_article(noun_phrase: str) -> str:
    clean = noun_phrase.strip()
    if not clean:
        return ""
    low = clean.lower()
    if re.match(r"^(a|an|the|two|three|four|five|several|multiple|\d+)\b", low):
        return clean
    article = "an" if low[0] in "aeiou" else "a"
    return f"{article} {clean}"


def _capitalize_sentence(sentence: str) -> str:
    clean = sentence.strip().rstrip(". ")
    if not clean:
        return ""
    return clean[0].upper() + clean[1:]


def estimate_prompt_tokens(prompt: str) -> int:
    """Estimates BPE/CLIP token count cleanly for live UI budget feedback."""
    words = re.findall(r"\w+", (prompt or "").strip())
    if not words:
        return 0
    return max(1, round(len(words) * 1.3))


def detect_prompt_conflicts(
    fields: dict[str, str],
    extra_prompt: str = "",
) -> list[str]:
    """Detects contradictory Text-to-Image builder settings that hurt prompt accuracy."""
    clean = {k: (v or "").strip() for k, v in fields.items()}
    warnings: list[str] = []

    pose_grp = _detect_posture_group(clean.get("pose", ""))
    action_grp = _detect_posture_group(clean.get("action", ""))
    if pose_grp and action_grp and pose_grp != action_grp:
        warnings.append(
            f"Pose ({pose_grp}) conflicts with Action ({action_grp}) — "
            "Smart Prompt Accuracy automatically prioritizes Action."
        )

    art_style = clean.get("art_style", "")
    style_and_extra = f"{clean.get('style', '')} {extra_prompt or ''}".lower()
    if art_style in _PHOTOREAL_ART_STYLES and any(
        marker in style_and_extra for marker in _CGI_OR_STYLIZED_MARKERS
    ):
        warnings.append(
            "Art Style is photorealistic, but Camera & Finish or Extra Details asks for CGI/3D/illustrated rendering — "
            "aligning both improves prompt accuracy."
        )
    elif (
        art_style
        and art_style in ART_STYLE_OPTIONS
        and art_style not in _PHOTOREAL_ART_STYLES
        and any(marker in clean.get("style", "").lower() for marker in _CAMERA_PHOTO_MARKERS)
    ):
        warnings.append(
            f"Art Style is '{art_style}', while Camera & Finish specifies literal film photography — "
            "clear Camera & Finish if the output looks too photographic."
        )

    bg_and_extra = f"{clean.get('background', '')} {extra_prompt or ''}"
    lighting_txt = clean.get("lighting", "")
    if _NIGHT_SCENE_RE.search(bg_and_extra) and _DAY_LIGHTING_RE.search(lighting_txt):
        warnings.append(
            "Background asks for a night/moonlit scene while Lighting specifies daytime sunlight — "
            "aligning both improves scene accuracy."
        )

    return warnings


def build_combined_prompt(fields: dict[str, str], extra_prompt: str = "") -> str:
    """Combines structured builder fields and optional custom details into one prompt."""
    clean = {k: (v or "").strip() for k, v in fields.items()}

    parts: list[str] = []

    art_style = clean.get("art_style", "")
    if art_style:
        parts.append(ART_STYLE_OPTIONS.get(art_style, art_style))

    nation = clean.get("nation", "")
    subject = clean.get("subject", "")
    if nation and subject:
        parts.append(f"{nation} {subject}")
    elif nation:
        parts.append(nation)
    elif subject:
        parts.append(subject)

    if clean.get("face"):
        parts.append(clean["face"])

    if clean.get("appearance"):
        parts.append(clean["appearance"])

    if clean.get("clothes"):
        parts.append(_format_clothes_clause(clean["clothes"]))

    if clean.get("pose"):
        parts.append(clean["pose"])

    if clean.get("action"):
        parts.append(clean["action"])

    if clean.get("background"):
        parts.append(_format_background_clause(clean["background"]))

    if clean.get("lighting"):
        parts.append(clean["lighting"])

    if clean.get("style"):
        parts.append(clean["style"])

    extra = (extra_prompt or "").strip().strip(",")
    if extra:
        parts.append(extra)

    return ", ".join(p.strip(", ") for p in parts if p.strip(", "))


def build_accurate_prompt(
    fields: dict[str, str],
    extra_prompt: str = "",
    *,
    model_key: str = "z-image-turbo-4bit",
) -> str:
    """Builds a high-accuracy prompt tailored to LLM/T5 vs CLIP image models.

    Front-loads Subject, Action, and User Custom Details, resolves Pose-vs-Action
    posture conflicts in favor of Action, fixes broken prepositions, and deduplicates
    repeated clauses across fields.
    """
    clean = {k: (v or "").strip().strip(",") for k, v in fields.items()}
    extra = (extra_prompt or "").strip().strip(",")

    art_style = clean.get("art_style", "")
    lead_medium, style_details = _split_art_style(art_style)

    nation = clean.get("nation", "")
    subject = clean.get("subject", "")
    if nation and subject:
        subject_phrase = f"{nation} {subject}"
    else:
        subject_phrase = nation or subject

    pose = clean.get("pose", "")
    action = clean.get("action", "")
    pose_grp = _detect_posture_group(pose)
    action_grp = _detect_posture_group(action)
    if pose_grp and action_grp and pose_grp != action_grp:
        pose = ""

    seen: set[str] = set()

    def _dedupe(text: str) -> str:
        if not text:
            return ""
        kept: list[str] = []
        for piece in text.split(","):
            sub = piece.strip()
            if not sub:
                continue
            norm = re.sub(r"\s+", " ", sub.lower().strip(" ."))
            if norm and norm not in seen:
                seen.add(norm)
                kept.append(sub)
        return ", ".join(kept)

    clothes_clause = _format_clothes_clause(clean.get("clothes", ""))
    bg_clause = _format_background_clause(clean.get("background", ""))

    # Compact, front-loaded comma structure for SD 1.5 CLIP (DreamShaper 8)
    if model_key == "dreamshaper-8":
        ordered = [
            subject_phrase,
            action,
            extra,
            lead_medium,
            clean.get("face", ""),
            clean.get("appearance", ""),
            clothes_clause,
            pose,
            bg_clause,
            clean.get("lighting", ""),
            clean.get("style", ""),
            style_details,
        ]
        clauses = [_dedupe(item) for item in ordered if item]
        return ", ".join(c for c in clauses if c)

    # Natural English sentence structure for LLM/T5 models (Z-Image Turbo Qwen3, FLUX.1)
    sentences: list[str] = []

    lead_clean = _dedupe(lead_medium)
    subj_clean = _dedupe(subject_phrase)
    action_clean = _dedupe(action)
    pose_clean = _dedupe(pose)

    if lead_clean and subj_clean:
        core_lead = f"{lead_clean} of {_with_article(subj_clean)}"
    else:
        core_lead = lead_clean or subj_clean

    s1_parts = [p for p in (core_lead, action_clean, pose_clean) if p]
    if s1_parts:
        sentences.append(_capitalize_sentence(", ".join(s1_parts)))

    extra_clean = _dedupe(extra)
    if extra_clean:
        sentences.append(_capitalize_sentence(extra_clean))

    identity_parts = [
        p
        for p in (
            _dedupe(clean.get("face", "")),
            _dedupe(clean.get("appearance", "")),
            _dedupe(clothes_clause),
        )
        if p
    ]
    if identity_parts:
        sentences.append(_capitalize_sentence(f"Featuring {', '.join(identity_parts)}"))

    bg_clean = _dedupe(bg_clause)
    lighting_clean = _dedupe(clean.get("lighting", ""))
    camera_clean = _dedupe(clean.get("style", ""))

    # Suppress redundant generic finish buzzwords when concrete lighting/camera/skin cues exist
    existing_context_low = " ".join(
        (clean.get("face", ""), lighting_clean, camera_clean, extra_clean)
    ).lower()
    filtered_finish_pieces: list[str] = []
    for piece in (style_details or "").split(","):
        sub = piece.strip()
        if not sub:
            continue
        sub_low = sub.lower()
        if lighting_clean and "true-to-life lighting" in sub_low:
            continue
        if "skin texture" in sub_low and "skin texture" in existing_context_low:
            continue
        if "film grain" in sub_low and "film" in existing_context_low:
            continue
        filtered_finish_pieces.append(sub)
    finish_clean = _dedupe(", ".join(filtered_finish_pieces))

    scene_parts: list[str] = []
    if bg_clean:
        scene_parts.append(f"Set {bg_clean}")
    for part in (lighting_clean, camera_clean, finish_clean):
        if part:
            scene_parts.append(part)
    if scene_parts:
        sentences.append(_capitalize_sentence(", ".join(scene_parts)))

    if not sentences:
        return ""
    return ". ".join(sentences) + "."


VIDEO_STYLE_OPTIONS: dict[str, str] = {
    "Cinematic Realistic Film": (
        "cinematic live-action film footage, natural lifelike motion, authentic skin texture, "
        "rich dynamic lighting, 24fps movie realism"
    ),
    "Donghua (3D Chinese Animation)": (
        "Chinese 3D donghua CG animation video, Unreal Engine 5 cinematic motion render, "
        "luminous porcelain skin, flowing intricate silk physics, ethereal xianxia atmosphere"
    ),
    "Japanese 2D Anime": (
        "high-budget Japanese 2D anime animation sequence, fluid sakuga movement, "
        "crisp expressive lineart, radiant cel-shaded lighting"
    ),
    "Studio Ghibli Watercolor Animation": (
        "Studio Ghibli hand-painted anime film animation, gentle breezy movement, "
        "warm nostalgic pastel palette, lush painterly scenery"
    ),
    "3D Pixar / Disney Animation": (
        "3D animated feature film style, Pixar and Disney quality lighting, "
        "expressive fluid character animation, soft subsurface scattering"
    ),
    "Handheld 35mm Documentary": (
        "authentic handheld 35mm film footage, subtle organic camera breathing, "
        "natural candid realism, soft analog film grain"
    ),
    "Music Video Slow-Motion": (
        "high-frame-rate stylized music video shot, smooth dreamlike slow motion, "
        "dramatic backlit glow, sleek atmospheric color grading"
    ),
    "High-Fashion Commercial Reel": (
        "luxury fashion campaign video reel, ultra-clean editorial lighting, "
        "poised runway grace, crisp razor-sharp focus"
    ),
    "Dreamy Ethereal Fantasy": (
        "dreamy fantasy cinema sequence, floating luminous particles, "
        "soft pro-mist highlight halation, magical tranquil atmosphere"
    ),
    "Cyberpunk Sci-Fi Cinema": (
        "futuristic cyberpunk live-action cinema, glowing neon wet reflections, "
        "anamorphic lens flare, moody atmospheric fog"
    ),
    "Vintage 1990s Film Camera": (
        "nostalgic 1990s camcorder and 16mm film footage, warm analog tones, "
        "gentle handheld motion, candid retro charm"
    ),
    "Soft Pastel Korean Drama Look": (
        "romantic Korean drama cinematography, soft airy pastel lighting, "
        "creamy shallow depth of field, warm emotional intimacy"
    ),
    "Nature & Travel Cinema": (
        "National Geographic travel cinema footage, sweeping scenic atmosphere, "
        "natural golden sunlight, ultra-crisp environmental texture"
    ),
    "Minimalist Studio Beauty Reel": (
        "clean luxury beauty commercial close-up video, soft studio Octabox glow, "
        "luminous dewy skin highlights, gentle poised movement"
    ),
}
for _v_name, _v_desc in EXTRA_VIDEO_STYLE_OPTIONS.items():
    VIDEO_STYLE_OPTIONS.setdefault(_v_name, _v_desc)

VIDEO_BUILDER_FIELDS: list[tuple[str, str, str]] = [
    (
        "video_style",
        "Video Style",
        "Select or type style (Cinematic Realistic, Donghua, Anime...)",
    ),
    (
        "camera_movement",
        "Camera Movement",
        "Select or type camera motion (pan, dolly, tracking shot...)",
    ),
    (
        "subject_motion",
        "Subject Motion",
        "Select or type what the subject does in motion...",
    ),
    (
        "motion_pace",
        "Motion Pace",
        "Select or type speed (slow-motion, gentle, smooth...)",
    ),
    (
        "facial_expression",
        "Expression & Gaze",
        "Select or type expression & eye contact change...",
    ),
    (
        "environment_motion",
        "Background Motion",
        "Select or type wind, waves, petals, bokeh lights...",
    ),
    (
        "video_lighting",
        "Lighting & Mood",
        "Select or type lighting & atmosphere...",
    ),
    (
        "video_camera",
        "Camera & Lens",
        "Select or type lens & cinema framing...",
    ),
    (
        "video_subject",
        "Subject / Scene (Optional for Image-to-Video)",
        "Optional for Image-to-Video; describe subject for Text-to-Video...",
    ),
]

VIDEO_FIELD_OPTIONS: dict[str, list[str]] = {
    "video_style": list(VIDEO_STYLE_OPTIONS.keys()),
    "camera_movement": [
        "smooth slow dolly-in toward subject",
        "gentle horizontal tracking shot following movement",
        "slow graceful orbit arc around subject",
        "locked-off tripod shot keeping composition steady",
        "slow cinematic pan left to right across scene",
        "subtle slow zoom-out revealing wide scenery",
        "soft handheld floating camera with natural breathing",
        "low-angle tracking glide emphasizing graceful stride",
        "slow tilt up from feet to smiling portrait",
        "gentle push-in into close-up eyes and expression",
        "sweeping aerial crane glide slowly descending",
        "crisp 180-degree reveal shot curving around shoulder",
    ],
    "subject_motion": [
        "walking forward slowly and turning head toward camera",
        "standing gracefully as breeze softly lifts hair and clothes",
        "twirling gently so silk dress and hair flow through the air",
        "tilting head warmly and smiling naturally into the lens",
        "brushing windblown strands of hair softly behind one ear",
        "lifting a warm ceramic mug and taking a relaxed sip",
        "looking thoughtfully out a sunlit window then glancing back",
        "strolling along shoreline barefoot beside gentle waves",
        "dancing smoothly with flowing graceful arm movements",
        "holding a clear umbrella while stepping through glowing rain",
        "adjusting sleeves in a poised martial arts stance",
        "blinking softly with a subtle joyful laugh",
        "turning gracefully around over one shoulder",
        "sitting calmly on steps gently swinging one foot",
    ],
    "motion_pace": [
        "smooth natural 24fps lifelike pacing",
        "dreamy silky slow-motion movement",
        "calm gentle unhurried rhythm",
        "graceful fluid continuous motion",
        "crisp steady cinematic cadence",
        "delicate micro-movements with tranquil stillness",
        "breezy energetic upbeat stride",
        "dramatic slow-building epic motion",
        "soft floating weightless glide",
        "relaxed candid everyday tempo",
        "subtle intimate breathing-pace motion",
        "sweeping grand cinematic momentum",
    ],
    "facial_expression": [
        "warm gentle smile brightening into soft eye contact",
        "serene composed expression with soft calm blinking",
        "playful bright laugh looking joyfully toward the lens",
        "dreamy soft-focus gaze with shy subtle half-smile",
        "confident poised editorial gaze holding steady camera contact",
        "curious wide-eyed wonder gazing toward glowing scenery",
        "tranquil peaceful expression bathed in warm sunlight",
        "sweet tender closed-lip smile glancing sideways then forward",
        "focused graceful determination in cinematic close-up",
        "relaxed candid warmth with natural rosy cheek glow",
        "expressive anime-style sparkling eyes widening gently",
        "radiant sunlit smile with wind-kissed natural poise",
    ],
    "environment_motion": [
        "soft ocean waves lapping onto wet golden sand in background",
        "delicate pink cherry blossom petals drifting slowly through air",
        "golden dust motes and sunbeams shimmering gently in breeze",
        "misty clouds rolling silently past ancient mountain peaks",
        "city neon bokeh lights shimmering across rain-slicked street",
        "tall green meadow grass and wildflowers swaying softly in wind",
        "warm paper lanterns swaying gently under evening sky",
        "sheer white window curtains billowing lightly in morning air",
        "autumn crimson maple leaves floating softly onto stone path",
        "snowflakes falling delicately past warm glowing cabin lights",
        "smooth water ripples reflecting sunset pastel colors",
        "clean minimalist studio backdrop keeping pure focus on subject",
    ],
    "video_lighting": [
        "warm golden hour sunlight casting soft halo rim glow",
        "soft morning window daylight through sheer white curtains",
        "pastel pink-and-amber sunset sky glow reflecting softly",
        "dramatic cinematic volumetric sunbeams through mist",
        "vivid cyan and magenta neon glow on damp evening surfaces",
        "soft luxury beauty Octabox key light with crisp hair rim",
        "warm tungsten cafe glow balanced against twilight blue",
        "cool silvery moonlight paired with warm glowing lanterns",
        "crisp overcast daylight with ultra-clean even skin tones",
        "dappled afternoon sunlight filtering through leafy canopy",
        "candlelit warm bokeh highlights with cozy intimacy",
        "bright airy high-key daylight with crystal eye catchlights",
    ],
    "video_camera": [
        "85mm f/1.4 cinema prime lens, shallow creamy bokeh",
        "35mm anamorphic lens, subtle oval bokeh flares, widescreen cinema",
        "50mm f/1.2 natural human-eye perspective, rich contrast",
        "Kodak Vision3 500T 35mm motion picture film look",
        "IMAX 70mm ultra-crisp dynamic range, true-to-life clarity",
        "ARRI Alexa Mini LF digital cinema color science",
        "medium format dreamy soft pro-mist filter highlight bloom",
        "Sony Venice 2 low-light cinema sensor, clean shadows",
        "24mm wide environmental cinema lens capturing vast scenery",
        "100mm macro beauty portrait lens capturing crisp eye detail",
        "classic Fujifilm Eterna soft cinema film LUT",
        "Unreal Engine 5 virtual cinema camera, crisp ray-traced highlights",
    ],
    "video_subject": [
        "cute young Korean woman in a cream linen blazer",
        "graceful young Japanese woman in a flowing white summer dress",
        "ethereal Chinese xianxia maiden in embroidered silk hanfu robes",
        "stylish young woman strolling through cozy evening city lights",
        "elegant fashion model in minimalist charcoal tailoring",
        "young woman in coral resort dress barefoot on a sunset beach",
        "cheerful anime heroine with bright expressive jewel-like eyes",
        "graceful dancer in flowing pastel chiffon skirt",
        "sunlit traveler carrying a vintage 35mm film camera",
        "young woman relaxing beside a cafe window with iced latte",
        "Nordic traveler in chunky knit sweater outside a snowy timber cabin",
        "tranquil lotus pavilion scene bathed in soft moonlight",
    ],
}
for _v_field_key, _v_extra_opts in EXTRA_VIDEO_FIELD_OPTIONS.items():
    if _v_field_key in VIDEO_FIELD_OPTIONS:
        VIDEO_FIELD_OPTIONS[_v_field_key] = _merge_unique_options(
            VIDEO_FIELD_OPTIONS[_v_field_key], _v_extra_opts
        )
VIDEO_FIELD_OPTIONS["video_style"] = list(VIDEO_STYLE_OPTIONS.keys())

VIDEO_PROMPT_PRESETS: list[dict[str, str]] = [
    {
        "name": "Sunset Beach Stroll",
        "video_style": "Cinematic Realistic Film",
        "camera_movement": "gentle horizontal tracking shot following movement",
        "subject_motion": "strolling along shoreline barefoot beside gentle waves",
        "motion_pace": "smooth natural 24fps lifelike pacing",
        "facial_expression": "warm gentle smile brightening into soft eye contact",
        "environment_motion": "soft ocean waves lapping onto wet golden sand in background",
        "video_lighting": "pastel pink-and-amber sunset sky glow reflecting softly",
        "video_camera": "85mm f/1.4 cinema prime lens, shallow creamy bokeh",
        "video_subject": "young woman in coral resort dress barefoot on a sunset beach",
    },
    {
        "name": "Celestial Donghua Wind",
        "video_style": "Donghua (3D Chinese Animation)",
        "camera_movement": "slow graceful orbit arc around subject",
        "subject_motion": "twirling gently so silk dress and hair flow through the air",
        "motion_pace": "dreamy silky slow-motion movement",
        "facial_expression": "serene composed expression with soft calm blinking",
        "environment_motion": "misty clouds rolling silently past ancient mountain peaks",
        "video_lighting": "dramatic cinematic volumetric sunbeams through mist",
        "video_camera": "Unreal Engine 5 virtual cinema camera, crisp ray-traced highlights",
        "video_subject": "ethereal Chinese xianxia maiden in embroidered silk hanfu robes",
    },
    {
        "name": "Seoul Morning Cafe",
        "video_style": "Soft Pastel Korean Drama Look",
        "camera_movement": "smooth slow dolly-in toward subject",
        "subject_motion": "lifting a warm ceramic mug and taking a relaxed sip",
        "motion_pace": "calm gentle unhurried rhythm",
        "facial_expression": "sweet tender closed-lip smile glancing sideways then forward",
        "environment_motion": "sheer white window curtains billowing lightly in morning air",
        "video_lighting": "soft morning window daylight through sheer white curtains",
        "video_camera": "50mm f/1.2 natural human-eye perspective, rich contrast",
        "video_subject": "cute young Korean woman in a cream linen blazer",
    },
    {
        "name": "Kyoto Sakura Breeze",
        "video_style": "Japanese 2D Anime",
        "camera_movement": "subtle slow zoom-out revealing wide scenery",
        "subject_motion": "turning gracefully around over one shoulder",
        "motion_pace": "graceful fluid continuous motion",
        "facial_expression": "curious wide-eyed wonder gazing toward glowing scenery",
        "environment_motion": "delicate pink cherry blossom petals drifting slowly through air",
        "video_lighting": "warm golden hour sunlight casting soft halo rim glow",
        "video_camera": "35mm anamorphic lens, subtle oval bokeh flares, widescreen cinema",
        "video_subject": "cheerful anime heroine with bright expressive jewel-like eyes",
    },
    {
        "name": "Tokyo Neon Rain Walk",
        "video_style": "Cyberpunk Sci-Fi Cinema",
        "camera_movement": "low-angle tracking glide emphasizing graceful stride",
        "subject_motion": "holding a clear umbrella while stepping through glowing rain",
        "motion_pace": "crisp steady cinematic cadence",
        "facial_expression": "confident poised editorial gaze holding steady camera contact",
        "environment_motion": "city neon bokeh lights shimmering across rain-slicked street",
        "video_lighting": "vivid cyan and magenta neon glow on damp evening surfaces",
        "video_camera": "ARRI Alexa Mini LF digital cinema color science",
        "video_subject": "stylish young woman strolling through cozy evening city lights",
    },
    {
        "name": "Studio Beauty Close-Up",
        "video_style": "Minimalist Studio Beauty Reel",
        "camera_movement": "gentle push-in into close-up eyes and expression",
        "subject_motion": "brushing windblown strands of hair softly behind one ear",
        "motion_pace": "delicate micro-movements with tranquil stillness",
        "facial_expression": "playful bright laugh looking joyfully toward the lens",
        "environment_motion": "clean minimalist studio backdrop keeping pure focus on subject",
        "video_lighting": "soft luxury beauty Octabox key light with crisp hair rim",
        "video_camera": "100mm macro beauty portrait lens capturing crisp eye detail",
        "video_subject": "elegant fashion model in minimalist charcoal tailoring",
    },
    {
        "name": "Ghibli Meadow Wind",
        "video_style": "Studio Ghibli Watercolor Animation",
        "camera_movement": "slow cinematic pan left to right across scene",
        "subject_motion": "walking forward slowly and turning head toward camera",
        "motion_pace": "soft floating weightless glide",
        "facial_expression": "radiant sunlit smile with wind-kissed natural poise",
        "environment_motion": "tall green meadow grass and wildflowers swaying softly in wind",
        "video_lighting": "bright airy high-key daylight with crystal eye catchlights",
        "video_camera": "24mm wide environmental cinema lens capturing vast scenery",
        "video_subject": "graceful young Japanese woman in a flowing white summer dress",
    },
    {
        "name": "Moonlit Lantern Pond",
        "video_style": "Dreamy Ethereal Fantasy",
        "camera_movement": "sweeping aerial crane glide slowly descending",
        "subject_motion": "standing gracefully as breeze softly lifts hair and clothes",
        "motion_pace": "dramatic slow-building epic motion",
        "facial_expression": "tranquil peaceful expression bathed in warm sunlight",
        "environment_motion": "warm paper lanterns swaying gently under evening sky",
        "video_lighting": "cool silvery moonlight paired with warm glowing lanterns",
        "video_camera": "medium format dreamy soft pro-mist filter highlight bloom",
        "video_subject": "tranquil lotus pavilion scene bathed in soft moonlight",
    },
]


def pick_random_video_preset(exclude_name: str | None = None) -> dict[str, str]:
    """Selects a random preset from VIDEO_PROMPT_PRESETS, avoiding immediate repeats."""
    candidates = [p for p in VIDEO_PROMPT_PRESETS if p["name"] != exclude_name]
    if not candidates:
        candidates = VIDEO_PROMPT_PRESETS
    return dict(random.choice(candidates))


def build_combined_video_prompt(fields: dict[str, str], extra_prompt: str = "") -> str:
    """Combines structured Video Prompt Builder fields and optional details."""
    clean = {k: (v or "").strip() for k, v in fields.items()}

    parts: list[str] = []

    video_style = clean.get("video_style", "")
    if video_style:
        parts.append(VIDEO_STYLE_OPTIONS.get(video_style, video_style))

    for field_key in (
        "video_subject",
        "subject_motion",
        "facial_expression",
        "camera_movement",
        "motion_pace",
        "environment_motion",
        "video_lighting",
        "video_camera",
    ):
        if clean.get(field_key):
            parts.append(clean[field_key])

    extra = (extra_prompt or "").strip().strip(",")
    if extra:
        parts.append(extra)

    return ", ".join(p.strip(", ") for p in parts if p.strip(", "))


_STYLIZED_VIDEO_STYLE_TOKENS: tuple[str, ...] = (
    "anime",
    "donghua",
    "guofeng",
    "manhwa",
    "webtoon",
    "ghibli",
    "pixar",
    "disney",
    "arcane",
    "spider-verse",
    "3d cgi",
    "3d animated",
    "hand-drawn",
    "stop-motion",
    "claymation",
    "puppet",
    "needle-felted",
    "origami",
    "watercolor",
    "oil painting",
    "impasto",
    "ukiyo-e",
    "woodblock",
    "sketch animation",
    "pixel art",
    "hd-2d",
    "isometric",
    "cel animation",
    "cel-shaded",
)

_STYLIZED_VIDEO_STYLE_NAMES: set[str] = {
    name
    for name, desc in VIDEO_STYLE_OPTIONS.items()
    if any(tok in f"{name} {desc}".lower() for tok in _STYLIZED_VIDEO_STYLE_TOKENS)
} | {
    "Donghua (3D Chinese Animation)",
    "Japanese 2D Anime",
    "Studio Ghibli Watercolor Animation",
    "3D Pixar / Disney Animation",
}

_LIVE_ACTION_CAMERA_MARKERS: tuple[str, ...] = (
    "kodak",
    "arri alexa",
    "sony venice",
    "imax 70mm",
    "35mm motion picture",
    "fujifilm eterna",
)

_MOVING_CAMERA_RE = re.compile(
    r"\b(dolly|tracking|orbit|pan|zoom|crane|handheld|tilt|glide|reveal|push-in|drone)\b",
    re.IGNORECASE,
)

_STATIC_CAMERA_RE = re.compile(
    r"\b(locked-off|tripod|static camera|stationary camera|fixed camera)\b",
    re.IGNORECASE,
)

_VIDEO_MOTION_CLAUSE_RE = re.compile(
    r"\b("
    r"24fps|30fps|60fps|slow[- ]motion|high-frame-rate|movie realism|"
    r"video reel|footage|animation sequence|motion picture|camcorder|"
    r"dolly[- ]in|dolly[- ]out|tracking shot|tracking glide|orbit arc|"
    r"locked-off tripod|cinematic pan|slow pan|camera pan|zoom[- ]out|zoom[- ]in|"
    r"handheld floating camera|camera breathing|slow tilt|push-in|aerial crane|"
    r"180-degree reveal|lifelike pacing|unhurried rhythm|continuous motion|"
    r"cinematic cadence|micro-movements|weightless glide|breathing-pace motion|"
    r"cinematic momentum|everyday tempo|steady fluid motion|smooth fluid motion|"
    r"natural lifelike motion|lifelike motion|sakuga movement|character animation"
    r")\b",
    re.IGNORECASE,
)

_VIDEO_WORD_CLEANUP_RE = re.compile(
    r"\b(24fps|30fps|60fps|slow-motion|slow motion|video reel|footage|video)\b",
    re.IGNORECASE,
)


def _split_video_style(video_style: str) -> tuple[str, str]:
    expanded = VIDEO_STYLE_OPTIONS.get(video_style, video_style).strip().strip(",")
    if not expanded:
        return "", ""
    if "," not in expanded:
        return expanded, ""
    lead, rest = expanded.split(",", 1)
    return lead.strip(), rest.strip()


def build_accurate_video_prompt(
    fields: dict[str, str],
    extra_prompt: str = "",
    *,
    is_i2v: bool = False,
) -> str:
    """Builds a chronological natural-language prompt tailored to Wan 2.2's UMT5-XXL encoder.

    - Front-loads user `extra_prompt`, subject, and primary motion for strong adherence.
    - Suppresses stale `video_subject` in Image-to-Video mode so the uploaded reference face
      and outfit are never overwritten.
    - Deduplicates repeated lighting/style/motion phrases across fields.
    """
    clean = {k: (v or "").strip().strip(",") for k, v in fields.items()}
    extra = (extra_prompt or "").strip().strip(",")

    video_style = clean.get("video_style", "")
    lead_style, style_details = _split_video_style(video_style)

    seen: set[str] = set()

    def _dedupe(text: str) -> str:
        if not text:
            return ""
        kept: list[str] = []
        for piece in text.split(","):
            sub = piece.strip()
            if not sub:
                continue
            norm = re.sub(r"\s+", " ", sub.lower().strip(" ."))
            if norm and norm not in seen:
                seen.add(norm)
                kept.append(sub)
        return ", ".join(kept)

    subject = "" if is_i2v else clean.get("video_subject", "")
    motion = clean.get("subject_motion", "")
    expression = clean.get("facial_expression", "")
    cam_move = clean.get("camera_movement", "")
    pace = clean.get("motion_pace", "")
    env_motion = clean.get("environment_motion", "")
    lighting = clean.get("video_lighting", "")
    camera = clean.get("video_camera", "")

    sentences: list[str] = []

    # Sentence 1: Core subject + primary motion (or motion-led for I2V)
    subj_clean = _dedupe(subject)
    motion_clean = _dedupe(motion)
    expr_clean = _dedupe(expression)
    extra_clean = _dedupe(extra)

    if is_i2v:
        if extra_clean:
            sentences.append(_capitalize_sentence(extra_clean))
        act_parts = [p for p in (motion_clean, expr_clean) if p]
        if act_parts:
            sentences.append(
                _capitalize_sentence(f"The subject moves naturally: {', '.join(act_parts)}")
            )
    else:
        if subj_clean:
            lead_parts = [p for p in (_with_article(subj_clean), motion_clean) if p]
            sentences.append(_capitalize_sentence(", ".join(lead_parts)))
        elif motion_clean:
            sentences.append(_capitalize_sentence(motion_clean))
        elif lead_style:
            lead_clean = _dedupe(lead_style)
            if lead_clean:
                sentences.append(_capitalize_sentence(lead_clean))

        if extra_clean:
            sentences.append(_capitalize_sentence(extra_clean))
        if expr_clean:
            sentences.append(_capitalize_sentence(f"Expression: {expr_clean}"))

    # Camera & pacing sentence
    cam_parts = [p for p in (_dedupe(cam_move), _dedupe(pace)) if p]
    if cam_parts:
        sentences.append(_capitalize_sentence(f"Camera: {', '.join(cam_parts)}"))

    # Environment motion sentence
    env_clean = _dedupe(env_motion)
    if env_clean:
        sentences.append(_capitalize_sentence(f"In the background, {env_clean}"))

    # Lighting, lens, and style finish sentence
    look_parts: list[str] = []
    for raw_piece in (
        _dedupe(lighting),
        _dedupe(camera),
        _dedupe(lead_style),
        _dedupe(style_details),
    ):
        if raw_piece:
            look_parts.append(raw_piece)
    if look_parts:
        sentences.append(_capitalize_sentence(", ".join(look_parts)))

    if not sentences:
        # Fallback if I2V dropped the only populated field
        fallback_subj = clean.get("video_subject", "")
        if fallback_subj:
            return _capitalize_sentence(fallback_subj) + "."
        return ""
    return ". ".join(sentences) + "."


def detect_video_prompt_conflicts(
    fields: dict[str, str],
    extra_prompt: str = "",
    *,
    is_i2v: bool = False,
) -> list[str]:
    """Detects contradictory Video Prompt Builder settings that degrade Wan 2.2 accuracy."""
    clean = {k: (v or "").strip() for k, v in fields.items()}
    warnings: list[str] = []

    if is_i2v and clean.get("video_subject"):
        warnings.append(
            "Reference image is active — the 'Subject / Scene' dropdown is automatically ignored "
            "in Smart Video Prompt mode so your uploaded face and outfit stay intact."
        )

    cam_move = clean.get("camera_movement", "")
    extra = extra_prompt or ""
    if _STATIC_CAMERA_RE.search(cam_move) and _MOVING_CAMERA_RE.search(extra):
        warnings.append(
            "Camera Movement is locked-off tripod, while Extra Details asks for moving camera motion."
        )
    elif _MOVING_CAMERA_RE.search(cam_move) and _STATIC_CAMERA_RE.search(extra):
        warnings.append(
            "Camera Movement asks for motion, while Extra Details specifies a locked-off/static camera."
        )

    v_style = clean.get("video_style", "")
    cam_and_extra = f"{clean.get('video_camera', '')} {extra}".lower()
    if v_style in _STYLIZED_VIDEO_STYLE_NAMES and any(
        m in clean.get("video_camera", "").lower() for m in _LIVE_ACTION_CAMERA_MARKERS
    ):
        warnings.append(
            f"Video Style is '{v_style}', while Camera & Lens specifies a live-action cinema sensor — "
            "clear Camera & Lens if frames drift too photographic."
        )
    elif (
        v_style
        and v_style not in _STYLIZED_VIDEO_STYLE_NAMES
        and any(m in cam_and_extra for m in ("unreal engine", "anime", "donghua", "3d render"))
    ):
        warnings.append(
            "Video Style is live-action realistic, while Camera & Lens or Extra Details asks for 3D/CGI/anime."
        )

    return warnings


def strip_video_motion_for_keyframe(prompt: str) -> str:
    """Removes temporal video/camera-pan jargon so Photo-First Stage 1 renders a crisp still frame."""
    text = (prompt or "").strip()
    if not text:
        return ""

    # Split into sentences first, then filter comma clauses inside each sentence
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    kept_sentences: list[str] = []

    for sent in raw_sentences:
        ends_period = sent.endswith(".")
        body = sent.rstrip(".!?").strip()
        if re.match(r"^camera\s*:", body, re.IGNORECASE):
            # Drop dedicated camera-motion sentence ("Camera: smooth slow dolly-in...")
            continue

        clauses = [c.strip() for c in body.split(",") if c.strip()]
        kept_clauses: list[str] = []
        for clause in clauses:
            if _VIDEO_MOTION_CLAUSE_RE.search(clause):
                continue
            cleaned_clause = _VIDEO_WORD_CLEANUP_RE.sub("", clause)
            cleaned_clause = re.sub(r"\s{2,}", " ", cleaned_clause).strip(" ,;:-")
            if cleaned_clause:
                kept_clauses.append(cleaned_clause)

        if kept_clauses:
            joined = ", ".join(kept_clauses)
            kept_sentences.append(f"{joined}." if ends_period else joined)

    result = " ".join(kept_sentences).strip()
    return result if result else text


def build_video_continuation_prompt(prompt: str, *, is_stylized: bool = False) -> str:
    """Builds a continuity-anchored prompt for Clip 2+ during multi-clip Wan 2.2 chaining."""
    clean = (prompt or "").strip().rstrip(".")
    if not clean:
        return ""
    if "exact same" in clean.lower() and "continuation" in clean.lower():
        return prompt.strip()

    if is_stylized:
        suffix = (
            "Seamless continuous continuation maintaining the exact same character design, "
            "facial features, outfit, color palette, and smooth fluid motion."
        )
    else:
        suffix = (
            "Seamless continuous continuation maintaining the exact same person, "
            "facial features, hairstyle, outfit, natural lighting, and smooth lifelike motion."
        )
    return f"{clean}. {suffix}"


def get_saved_prompts_path() -> Path:
    """Returns the JSON path used to persist prompts across app restarts."""
    override = os.environ.get("STUDIO_SAVED_PROMPTS_PATH", "").strip()
    if override:
        return Path(override)
    return SAVED_PROMPTS_PATH


def _default_saved_prompts() -> dict[str, Any]:
    return {
        "t2i_fields": {key: "" for key, _title, _ph in BUILDER_FIELDS},
        "t2v_fields": {key: "" for key, _title, _ph in VIDEO_BUILDER_FIELDS},
        "t2i_prompt": "",
        "i2i_prompt": "",
        "t2v_prompt": "",
    }


def load_saved_prompts(path: Path | None = None) -> dict[str, Any]:
    """Loads saved Text-to-Image, Image-to-Image, and Text-to-Video prompts from disk."""
    target = path if path is not None else get_saved_prompts_path()
    result = _default_saved_prompts()
    if not target.is_file():
        return result

    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return result

    if not isinstance(data, dict):
        return result

    raw_fields = data.get("t2i_fields")
    if isinstance(raw_fields, dict):
        for key, _title, _ph in BUILDER_FIELDS:
            if key in raw_fields and raw_fields[key] is not None:
                result["t2i_fields"][key] = str(raw_fields[key])

    raw_v_fields = data.get("t2v_fields")
    if isinstance(raw_v_fields, dict):
        for key, _title, _ph in VIDEO_BUILDER_FIELDS:
            if key in raw_v_fields and raw_v_fields[key] is not None:
                result["t2v_fields"][key] = str(raw_v_fields[key])

    if data.get("t2i_prompt") is not None:
        result["t2i_prompt"] = str(data["t2i_prompt"])
    if data.get("i2i_prompt") is not None:
        result["i2i_prompt"] = str(data["i2i_prompt"])
    if data.get("t2v_prompt") is not None:
        result["t2v_prompt"] = str(data["t2v_prompt"])

    return result


def save_saved_prompts(
    t2i_fields: dict[str, str] | None = None,
    t2i_prompt: str | None = None,
    i2i_prompt: str | None = None,
    t2v_prompt: str | None = None,
    t2v_fields: dict[str, str] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Atomically merges and saves prompts to disk so they persist across restarts."""
    target = path if path is not None else get_saved_prompts_path()
    state = load_saved_prompts(target)

    if t2i_fields is not None:
        for key, _title, _ph in BUILDER_FIELDS:
            state["t2i_fields"][key] = str(t2i_fields.get(key) or "")

    if t2v_fields is not None:
        for key, _title, _ph in VIDEO_BUILDER_FIELDS:
            state["t2v_fields"][key] = str(t2v_fields.get(key) or "")

    if t2i_prompt is not None:
        state["t2i_prompt"] = str(t2i_prompt)

    if i2i_prompt is not None:
        state["i2i_prompt"] = str(i2i_prompt)

    if t2v_prompt is not None:
        state["t2v_prompt"] = str(t2v_prompt)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(target)
    return state
