// What a place is, how long it takes, and when it makes sense to go.
// windows are the sensible [earliest, latest] start times, in minutes since midnight.
const h = n => n * 60;
export const CATS = {
  coffee:  { short: 'Coffee', label: 'Coffee & breakfast', mins: 35,  windows: [[h(8), h(11)]],              color: '#a8623a' },
  meal:    { short: 'Meal', label: 'Sit-down meal',      mins: 80,  windows: [[h(12), h(14.5)], [h(18.5), h(21)]], color: '#e4483b' },
  quick:   { short: 'Bite', label: 'Quick bite',         mins: 30,  windows: [[h(11.5), h(21)]],           color: '#f08a24' },
  sweet:   { short: 'Sweet', label: 'Something sweet',    mins: 20,  windows: [[h(12.5), h(22.5)]],         color: '#e85f9c' },
  sight:   { short: 'Sight', label: 'Landmark',           mins: 50,  windows: [[h(9), h(16.5)]],              color: '#3566d6' },
  look:    { short: 'Quick look', label: 'Quick look',         mins: 25,  windows: [[h(8.5), h(20)]],            color: '#3566d6' },
  museum:  { short: 'Museum', label: 'Museum',             mins: 120, windows: [[h(10), h(15.5)]],           color: '#7a4fd0' },
  view:    { short: 'View', label: 'Viewpoint',          mins: 35,  windows: [[h(7), h(19)]],              color: '#1f9e8f' },
  nature:  { short: 'Outdoors', label: 'Outdoors',           mins: 100, windows: [[h(7.5), h(16)]],            color: '#3f9a45' },
  shop:    { short: 'Shops', label: 'Shopping',           mins: 75,  windows: [[h(10), h(20)]],             color: '#c2477f' },
  fun:     { short: 'Theme park', label: 'Theme park',         mins: 240, windows: [[h(10), h(15)]],             color: '#e0a100' },
  evening: { short: 'Evening', label: 'Evening out',        mins: 120, windows: [[h(17), h(21)]],             color: '#4b3fa7' },
  area:    { short: 'Stroll', label: 'Neighbourhood',      mins: 60,  windows: [[h(9), h(20)]],              color: '#2c86a8' },
};

const NAME_RULES = [
  ['view',   /sky garden|\bview from\b/i],
  ['area',   /covent garden/i],
  ['sweet',  /gelat|ice.?cream|milk bar|dessert|pasticc|patisserie|tiramis|chocolat|donut|doughnut|cupcake/i],
  ['quick',  /pizza al taglio|pizzarium|trapizzin|suppl[iì]|street food|taco|kebab|shawarma|sandwich|panin|burger|vinaio|hot dog|food truck/i],
  ['coffee', /coffee|caff[eèé]|\bcafe\b|espresso|bakery|\bbuns?\b|\bforno\b|breakfast|brunch|roaster|tea ?house/i],
  ['meal',   /pizz|restaurant|ristorante|trattoria|osteria|bistro|brasserie|grill|kitchen|cucina|dinner|sushi|ramen|noodle|dishoom|pasta|steak/i],
  ['evening',/night market|global village|\bbar\b|\bpub\b|cocktail|rooftop|speakeasy|night ?club|jazz|brewery|theatre|theater|opera/i],
  ['fun',    /theme park|worlds of|disney|universal studios|water ?park|aquaventure|legoland|zoo\b|aquarium/i],
  ['nature', /canyon(?!.*(overlook|sign|dam|visitor))|trail(?!.*time)|hike|waterfall|national (park|monument)(?!.*sign)|beach|forest|gorge|cave|lake\b|botanic|garden/i],
  ['view',   /viewpoint|overlook|\bpoint\b|lookout|watchtower|\bhill\b|bend|\brim\b|observation|vista|skydeck/i],
  ['museum', /museum|museo|mus[ée]e|galler(y|ia)|exhibition/i],
  ['shop',   /mall|market|mercato|souk|souq|bazaa?r|\bmart\b|shopping|outlet|store\b|books/i],
  ['look',   /monument|statue|memorial|fountain|\bsquare\b|\bcircus\b|platform 9|big ben|kirkyard|graveyard|cemetery|\bst\.?$/i],
  ['area',   /\bwalk\b|\bstreet\b|\bmile\b|quarter|district|old town|neighbou?rhood/i],
  ['sight',  /castle|cathedral|church|mosque|temple|basilica|palace|tower|monument|fountain|fontana|piazza|bridge|frame|khalifa|visitor center|statue|ruins|\bsign\b|monorail/i],
];
const KIND_RULES = [
  ['sweet',  /^(ice_cream|confectionery|pastry|chocolate)$/],
  ['coffee', /^(cafe|coffee|bakery)$/],
  ['quick',  /^(fast_food|food_court)$/],
  ['meal',   /^restaurant$/],
  ['evening',/^(bar|pub|beer|nightclub|theatre|biergarten)$/],
  ['fun',    /^(theme_park|zoo|aquarium|water_park)$/],
  ['museum', /^(museum|gallery|art_gallery)$/],
  ['view',   /^viewpoint$/],
  ['nature', /^(park|nature_reserve|garden|national_park)$/],
  ['shop',   /^(shop|mall|marketplace|clothing_store|grocery|department_store|supermarket)$/],
  ['sight',  /^(attraction|artwork|monument|castle|ruins|place_of_worship|memorial|information)$/],
];

/** Your own note wins, then the name, then what OpenStreetMap says. Returns null when unsure. */
export function categorize(place, kinds = []) {
  const note = place.note || '';
  for (const [cat, re] of NAME_RULES) if (note.length > 2 && re.test(note)) {
    // "pizza" as a note on a by-the-slice counter is still a quick bite
    if (cat === 'meal' && (/taglio|pizzarium/i.test(place.name) || kinds.includes('fast_food'))) return 'quick';
    return cat;
  }
  const byKind = KIND_RULES.find(([, re]) => kinds.some(t => re.test(t)))?.[0];
  const byName = NAME_RULES.find(([, re]) => re.test(place.name))?.[0];
  // OSM is more precise about food than a name is ("cucina" can be a deli or a restaurant).
  if (byKind && ['sweet', 'quick', 'coffee', 'meal'].includes(byKind) && (!byName || ['sweet', 'quick', 'coffee', 'meal'].includes(byName)))
    return byName === 'sweet' || byName === 'quick' ? byName : byKind;
  return byName || byKind || null;
}
