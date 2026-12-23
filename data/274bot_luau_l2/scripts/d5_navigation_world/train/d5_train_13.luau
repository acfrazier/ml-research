--!nonstrict
manifest {
    apiVersion = 2,
    name = "Scene Loc Action Dispatcher",
    version = "1.0.0",
    author = "274bot",
    description = "Locates a scene object, verifies adjacent walkability, approaches, and dispatches an action.",
    category = "Interaction",
    tags = { "locs", "walkable", "interact", "dialog" },
    settings = {
        locName = { type = "string", default = "Range", label = "Loc name" },
        action = { type = "string", default = "Cook", label = "Loc action" },
        radius = { type = "number", default = 14, min = 2, max = 32, label = "Scan radius" },
        useExactId = { type = "boolean", default = false, label = "Use exact loc id" },
    },
    capabilities = {},
}

local OFFSETS = { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } }

local function findStandTile(api: Api, tile: Tile): Tile
    for _, off in ipairs(OFFSETS) do
        local tx, tz = tile.x + off[1], tile.z + off[2]
        if api.walkable(tx, tz, tile.level) then
            return { x = tx, z = tz, level = tile.level }
        end
    end
    return tile
end

return {
    tick = function(api: Api)
        local name = api.settings.str("locName", "Range")
        local action = api.settings.str("action", "Cook")
        local rad = api.settings.num("radius", 14)

        local found = api.locs({ name = name, radius = rad })
        if #found == 0 then
            api.stop("no loc matched: " .. name)
        end

        local loc = found[1]
        local stand = findStandTile(api, loc.tile)
        local walked = api.walk.near(stand.x, stand.z, stand.level, 1)
        if walked.failed then
            api.stop("cannot approach " .. loc.name)
        end

        if api.settings.bool("useExactId", false) then
            api.interact.loc(loc.tile.x, loc.tile.z, loc.tile.level, action, loc.id)
        else
            api.loc.interact(loc.tile, action)
        end
        api.wait()
        api.dialog.continue()
        api.wait()
        api.log("dispatched", action, "on", loc.name, "id=" .. tostring(loc.id))
        api.stop("loc interaction finished")
    end,
}
