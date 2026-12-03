(function (root) {
  const LABELS = root.SafeWalkNearbyPlaces;

  function inferredCategory(query) {
    const value = String(query || '').trim().toLowerCase();
    const rules = [
      [/hospital/, 'hospital'], [/clinic|medical centre|medical center/, 'clinic'],
      [/doctor|doctors/, 'doctors'], [/pharmacy|chemist|medical store|drug store/, 'pharmacy'],
      [/police/, 'police'], [/toilet|restroom|washroom|public loo/, 'public_toilet'],
      [/restaurant|eatery/, 'restaurant'], [/cafe|coffee shop/, 'cafe'],
      [/bench|waiting place|place to wait/, 'waiting_place'],
      [/metro|subway/, 'metro'], [/bus stop|bus station|bus/, 'bus'],
      [/railway|rail station|train station/, 'rail_station'], [/transport|transit/, 'public_transport']
    ];
    const match = rules.find(([pattern]) => pattern.test(value));
    return match ? match[1] : null;
  }

  function queryParams(point, category, query) {
    const params = new URLSearchParams({
      latitude: String(point.latitude), longitude: String(point.longitude), radius_km: '3'
    });
    if (category) params.set('category', category);
    if (query) params.set('q', query);
    return params;
  }

  function renderAddress(address, escapeHtml) {
    const value = LABELS.addressLabel(address);
    return value ? `Address: ${escapeHtml(value)}` : 'Address not provided by OpenStreetMap';
  }

  function mount(config) {
    let map = null, layer = null, feedbackLayer = null, resizeObserver = null;
    const $ = config.$;

    function invalidate() {
      if (map) requestAnimationFrame(() => map.invalidateSize({pan: false}));
    }

    async function initMap(center) {
      if (!root.L) throw new Error('The map library did not load. Choose a place with the map picker or retry later.');
      const mapElement = $('places-map');
      mapElement.classList.remove('hidden');
      if (map) { invalidate(); if (center) map.setView([center.latitude, center.longitude], 14); return; }
      const mapConfig = await config.api('/api/map/config');
      map = root.L.map('places-map').setView([center.latitude, center.longitude], 14);
      const tiles = root.L.tileLayer(mapConfig.tile_url, {maxZoom: 19, attribution: mapConfig.attribution}).addTo(map);
      tiles.on('tileerror', () => config.message('near-msg', 'Map tiles are unavailable right now. Search results can still be shown below.'));
      layer = root.L.layerGroup().addTo(map);
      feedbackLayer = root.L.layerGroup().addTo(map);
      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver(invalidate);
        resizeObserver.observe($('places-map'));
      }
      root.addEventListener('resize', invalidate);
      invalidate();
    }

    function setEmpty(message) {
      if (layer) layer.clearLayers();
      $('places').innerHTML = `<div class="card">${config.escapeHtml(message)}</div>`;
    }

    async function search() {
      const query = $('need').value.trim();
      const explicitCategory = $('need-category').value;
      const category = explicitCategory || inferredCategory(query);
      const textQuery = inferredCategory(query) && !explicitCategory ? '' : query;
      const center = LABELS.resolveNearbyLocation({
        selected: config.getSelectedLocation(),
        current: config.getCurrentLocationPoint(),
        savedManual: config.getSavedManualLocation()
      });

      if (!center) {
        $('places-map').classList.add('hidden');
        setEmpty('Choose a location to search: use current location, choose a point on the map, or sign in and set a saved manual location in Profile.');
        config.message('near-msg', 'Select a location before searching nearby facilities.', true);
        return;
      }

      let mapError = null;
      try { await initMap(center); }
      catch (error) { mapError = error.message; $('places-map').classList.add('hidden'); }

      const searchButton = $('near-btn');
      searchButton.disabled = true;
      config.message('near-msg', 'Searching nearby OpenStreetMap facilities…');
      $('places').innerHTML = '<div class="card" role="status">Loading nearby places…</div>';
      try {
        const params = queryParams(center, category, textQuery);
        const result = await config.api(`/api/facilities?${params}`);
        const items = result.items || [];
        if (layer && map) {
          layer.clearLayers();
          map.setView([center.latitude, center.longitude], 14);
          for (const item of items) {
            const address = LABELS.addressLabel(item.address);
            const marker = root.L.marker([item.latitude, item.longitude]).addTo(layer);
            const content = document.createElement('div');
            const title = document.createElement('strong'); title.textContent = item.name || LABELS.facilityLabel(item.category);
            const detail = document.createElement('p'); detail.textContent = `${LABELS.facilityLabel(item.category)} · ${address || 'Address not provided by OpenStreetMap'} · ${Number(item.distance_km).toFixed(2)} km away`;
            content.append(title, detail);
            if (config.selectDestination) {
              const choose = document.createElement('button'); choose.type = 'button'; choose.className = 'button secondary'; choose.textContent = 'Use as destination';
              choose.onclick = () => config.selectDestination(item);
              content.append(choose);
            }
            marker.bindPopup(content);
          }
          feedbackLayer.clearLayers();
          try {
            const community=await config.api(`/api/ratings/community?latitude=${center.latitude}&longitude=${center.longitude}&limit=200`);
            const groups=new Map();
            for(const feedback of community.entries||[]){const point=feedback.map_point;if(!point)continue;const key=`${point.latitude},${point.longitude}`;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(feedback)}
            for(const rows of groups.values()){
              const feedback=rows[0],point=feedback.map_point;
              const marker=root.L.circleMarker([point.latitude,point.longitude],{radius:9,color:'#8063a6',weight:3,fillColor:'#eee9f4',fillOpacity:.95}).addTo(feedbackLayer);
              const content=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('p'),open=document.createElement('button');title.textContent=feedback.location;detail.textContent=`${rows.length} approved community contribution(s); unverified opinions.`;open.type='button';open.className='button secondary';open.textContent='Open feedback details';open.onclick=()=>root.dispatchEvent(new CustomEvent('safewalk:feedback-open',{detail:{id:feedback.id}}));content.append(title,detail,open);marker.bindPopup(content);
            }
          } catch { /* Community feedback is optional nearby map context. */ }
          if (items.length) {
            const bounds = root.L.latLngBounds([[center.latitude, center.longitude], ...items.map(item => [item.latitude, item.longitude])]);
            map.fitBounds(bounds.pad(0.15), {maxZoom: 15});
          }
        }
        $('places').innerHTML = items.length
          ? items.map(item => {
              const address = LABELS.addressLabel(item.address);
              return `<div class="card"><strong>${config.escapeHtml(item.name || LABELS.facilityLabel(item.category))}</strong><br>` +
                `<small>${config.escapeHtml(LABELS.facilityLabel(item.category))} · ${Number(item.distance_km).toFixed(2)} km away</small><br>` +
                `<small>${renderAddress(address, config.escapeHtml)}</small><br>` +
                '<small>Source: OpenStreetMap local cache</small><br>' +
                `<button class="button secondary" type="button" data-facility-destination="${config.escapeHtml(item.id || `${item.latitude},${item.longitude}`)}">Use as destination</button></div>`;
            }).join('')
          : `<div class="card">${config.escapeHtml(result.message || 'No matching mapped places were found within 3 km. Try another category or location.')}</div>`;
        config.message('near-msg', `${items.length} result(s) near your selected ${center.source} location. Opening status is not available in this map data.${mapError ? ` Map preview unavailable: ${mapError}` : ''}`);
        $('places').querySelectorAll('[data-facility-destination]').forEach(button => {
          const item = items.find(candidate => String(candidate.id || `${candidate.latitude},${candidate.longitude}`) === button.dataset.facilityDestination);
          button.onclick = () => item && config.selectDestination?.(item);
        });
        invalidate();
      } catch (error) {
        setEmpty(`Nearby search failed: ${error.message}. Check your connection and try again.`);
        config.message('near-msg', `Nearby search failed: ${error.message}`, true);
      } finally {
        searchButton.disabled = false;
      }
    }

    $('near-btn').addEventListener('click', search);
    $('near-map-open').addEventListener('click', () => {
      config.getLocationPicker().open('nearby').catch(error => config.message('near-msg', error.message, true));
    });
    $('near-use-location').addEventListener('click', async () => {
      try {
        await config.selectCurrentPlace('nearby', 'near-msg');
        await search();
      } catch (_) { /* The location helper already explains permission and lookup failures. */ }
    });
    $('need').addEventListener('keydown', event => { if (event.key === 'Enter') search(); });
    $('need-category').addEventListener('change', search);
    return {search, invalidate};
  }

  const api = {inferredCategory, mount, queryParams, renderAddress};
  root.SafeWalkNearbyApp = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
