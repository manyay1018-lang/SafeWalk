(function (root) {
  function approximatePin(latitude, longitude) {
    const lat = Number(latitude), lon = Number(longitude);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180)
      throw new Error('The selected map point is invalid.');
    return {
      name: 'Pinned location',
      address: `Approximate pin coordinates ${lat.toFixed(3)}, ${lon.toFixed(3)} · address lookup unavailable`,
      latitude: lat, longitude: lon, source: 'selected map pin', fallback: true
    };
  }

  function mount(config) {
    const $ = id => document.getElementById(id);
    const dialog = $('location-picker');
    const leaflet = () => root.L;
    let map = null, layer = null, target = 'destination', selection = null, pin = null;
    let reverseSequence = 0, searchSequence = 0, searchTimer = null;
    const pinIcon = color => leaflet().divIcon({className: '', html: `<div class="map-pin ${color}"></div>`, iconSize: [28, 38], iconAnchor: [14, 34]});

    function setCaption(place) {
      $('picker-selection-name').textContent = place?.name || 'No location selected';
      $('picker-selection-address').textContent = place?.address || 'Search or tap the map.';
      $('picker-confirm').disabled = !place;
    }

    function rebuildMarkers() {
      if (!map || !layer) return;
      layer.clearLayers();
      const current = config.getCurrentLocation();
      if (current) leaflet().marker(current, {icon: pinIcon('current'), keyboard: false}).bindTooltip('Current location').addTo(layer);
      for (const key of ['start', 'destination']) {
        const place = config.selectedPlaces[key];
        if (place && !(selection && key === target)) {
          leaflet().marker([place.latitude, place.longitude], {icon: pinIcon(key === 'start' ? 'start' : 'destination')})
            .bindTooltip(key === 'start' ? 'Starting point' : 'Destination').addTo(layer);
        }
      }
      if (selection) {
        pin = leaflet().marker([selection.latitude, selection.longitude], {icon: pinIcon(target === 'start' ? 'start' : 'destination'), draggable: true});
        pin.on('dragend', () => {
          const point = pin.getLatLng();
          stagePin(point.lat, point.lng);
        });
        pin.addTo(layer);
      } else pin = null;
    }

    function showSearchResults(result) {
      const list = $('picker-search-results');
      list.replaceChildren();
      const items = result.items || [];
      if (!items.length) {
        list.classList.add('hidden');
        $('picker-status').textContent = result.message || 'No matching place was found.';
        return;
      }
      for (const place of items) {
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'suggestion'; button.setAttribute('role', 'option');
        const name = document.createElement('strong'); name.textContent = place.name;
        const address = document.createElement('small'); address.textContent = place.address || place.source || '';
        button.append(name, address);
        button.onclick = () => {
          $('picker-search-results').classList.add('hidden');
          stagePlace(place, false);
          if (map) map.setView([place.latitude, place.longitude], 16);
        };
        list.appendChild(button);
      }
      list.classList.remove('hidden');
      $('picker-status').textContent = result.message || 'Select the matching place.';
    }

    async function search(query, sequence) {
      const cached = config.cachedPlaceSearch(query, false);
      if (cached) { if (sequence === searchSequence) showSearchResults(cached); return; }
      try {
        const result = await config.api(`/api/places/search?q=${encodeURIComponent(query)}&limit=7`);
        if (sequence !== searchSequence) return;
        config.cachePlaceSearch(query, result, false);
        showSearchResults(result);
      } catch (error) {
        if (sequence === searchSequence) $('picker-status').textContent = `Place search failed: ${error.message}`;
      }
    }

    async function stagePlace(place, reverse) {
      const sequence = ++reverseSequence;
      selection = {...place};
      setCaption(selection);
      rebuildMarkers();
      if (!reverse) return;
      $('picker-status').textContent = 'Looking up an address for this pin…';
      try {
        const result = await config.api(`/api/places/reverse?latitude=${encodeURIComponent(selection.latitude)}&longitude=${encodeURIComponent(selection.longitude)}`);
        if (sequence !== reverseSequence) return;
        selection = {...selection, name: result.name, address: result.address, source: result.source, fallback: result.fallback};
        setCaption(selection);
        $('picker-status').textContent = result.fallback ? 'Address lookup failed. You may still confirm this approximate pin.' : 'Place address found. Adjust the pin or confirm this location.';
      } catch {
        if (sequence !== reverseSequence) return;
        $('picker-status').textContent = 'Address lookup failed. You may still confirm this approximate pin.';
      }
    }

    function stagePin(latitude, longitude) {
      try { stagePlace(approximatePin(latitude, longitude), true); }
      catch (error) { $('picker-status').textContent = error.message; }
    }

    async function open(which) {
      target = which;
      $('picker-title').textContent = which === 'start' ? 'Choose starting point' : 'Choose destination';
      $('picker-instructions').textContent = which === 'start' ? 'Search, use your location, or tap the map.' : 'Search or tap the map to place a destination pin.';
      $('picker-search-input').value = '';
      $('picker-search-results').classList.add('hidden');
      $('picker-status').textContent = 'Tap the map, drag the pin, or search for a place.';
      selection = config.selectedPlaces[which] ? {...config.selectedPlaces[which]} : null;
      setCaption(selection);
      dialog.classList.remove('hidden');
      document.body.classList.add('picker-open');
      if (!leaflet()) {
        $('picker-status').textContent = 'Interactive map unavailable because the map library did not load. You can still search and confirm a place.';
        return;
      }
      if (!map) {
        let setup;
        try { setup = await config.api('/api/map/config'); }
        catch (error) {
          $('picker-status').textContent = `Map setup failed: ${error.message}. You can still search and confirm a place.`;
          return;
        }
        let center = config.getCurrentLocation();
        if (!center && selection) center = [selection.latitude, selection.longitude];
        if (!center && setup.center) center = [setup.center.latitude, setup.center.longitude];
        if (!center) throw new Error('The road map center is unavailable. Search for a place instead.');
        map = leaflet().map('picker-map', {zoomControl: true}).setView(center, 14);
        leaflet().tileLayer(setup.tile_url, {maxZoom: 19, attribution: setup.attribution}).addTo(map);
        layer = leaflet().layerGroup().addTo(map);
        map.on('click', event => stagePin(event.latlng.lat, event.latlng.lng));
      }
      const center = selection ? [selection.latitude, selection.longitude] : config.getCurrentLocation();
      if (center) map.setView(center, 15);
      rebuildMarkers();
      window.setTimeout(() => map.invalidateSize(), 80);
      $('picker-search-input').focus();
    }

    function close() {
      dialog.classList.add('hidden');
      document.body.classList.remove('picker-open');
      $('picker-search-results').classList.add('hidden');
      selection = null;
    }

    $('picker-search-input').addEventListener('input', () => {
      const query = $('picker-search-input').value.trim();
      const sequence = ++searchSequence;
      clearTimeout(searchTimer);
      $('picker-search-results').classList.add('hidden');
      if (query.length < 2) return;
      const cached = config.cachedPlaceSearch(query, false);
      if (cached) { showSearchResults(cached); return; }
      searchTimer = window.setTimeout(() => search(query, sequence), 900);
    });
    $('picker-use-current').onclick = async () => {
      try {
        const coordinates = await config.locate();
        config.setCurrentLocation(coordinates);
        const place = {id: 'device-current', name: 'My current location', address: 'Current device location',
          latitude: coordinates[0], longitude: coordinates[1], source: 'device location'};
        await stagePlace(place, false);
        if (map) map.setView(coordinates, 16);
        $('picker-status').textContent = 'Current location selected. Confirm to use it.';
      } catch (error) {
        $('picker-status').textContent = root.SafeWalkTravel.placeLocationError(error);
      }
    };
    $('picker-confirm').onclick = () => {
      if (!selection) return;
      config.setSelectedPlace(target, selection);
      close();
    };
    $('picker-cancel').onclick = close;
    $('picker-close').onclick = close;
    document.addEventListener('keydown', event => { if (event.key === 'Escape' && !dialog.classList.contains('hidden')) close(); });
    return {open, close};
  }

  const api = {approximatePin, mount};
  root.SafeWalkLocationPicker = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
