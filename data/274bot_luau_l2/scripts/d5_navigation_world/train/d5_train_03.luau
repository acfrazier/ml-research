--!nonstrict
manifest {
    apiVersion = 2,
    name = "Gate and Ladder Traverser",
    version = "1.0.0",
    author = "274bot",
    description = "Opens a nearby gate, climbs a ladder by id, and walks near the staging tile.",
    category = "Navigation",
    tags = { "locs", "gate", "ladder", "traversal" },
    settings = {
        scanRadius = {
            type = "number",
            default = 12,
            min = 2,
            max = 32,
            label = "Loc scan radius",
        },
    },
    capabilities = {},
}

local TARGET = { x = 3228, z = 3222, level = 0 }

return {
    tick = function(api: Api)
        local radius = api.settings.num("scanRadius", 12)
        local gates = api.locs({ name = "Gate", radius = radius })
        if #gates > 0 then
            local g = gates[1]
            api.log("opening gate at", g.tile.x, g.tile.z)
            api.loc.interact(g.tile, "Open")
            api.wait()
        end

        local ladders = api.locs({ name = "Ladder", radius = radius })
        if #ladders > 0 then
            local lad = ladders[1]
            api.log("climbing ladder id", lad.id)
            api.interact.loc(lad.tile.x, lad.tile.z, lad.tile.level, "Climb-down", lad.id)
            api.wait()
        end

        local res = api.walk.near(TARGET.x, TARGET.z, TARGET.level, 2)
        if not res.ok then
            api.stop("could not reach chamber tile")
        end
        api.stop("traversal complete")
    end,
}
