--!nonstrict
manifest {
    apiVersion = 2,
    name = "Anvil Station Helper",
    version = "1.0.0",
    author = "274bot",
    description = "Finds a nearby Anvil, verifies an adjacent walkable tile, approaches, and triggers Smith.",
    category = "Interaction",
    tags = { "anvil", "locs", "walkable", "dialog" },
    settings = {
        stationName = { type = "string", default = "Anvil", label = "Station loc" },
        action = { type = "string", default = "Smith", label = "Station action" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        local station = api.settings.str("stationName", "Anvil")
        local action = api.settings.str("action", "Smith")
        local rows = api.locs({ name = station, radius = 15 })
        if #rows == 0 then
            api.stop("station not found: " .. station)
        end

        local anvil = rows[1]
        local standX, standZ = anvil.tile.x, anvil.tile.z
        if api.walkable(anvil.tile.x + 1, anvil.tile.z, anvil.tile.level) then
            standX = anvil.tile.x + 1
        elseif api.walkable(anvil.tile.x, anvil.tile.z + 1, anvil.tile.level) then
            standZ = anvil.tile.z + 1
        end

        local moved = api.walk.near(standX, standZ, anvil.tile.level, 1)
        if moved.failed then
            api.stop("walk to anvil failed")
        end

        api.loc.interact(anvil.tile, action)
        api.wait()
        api.dialog.continue()
        api.wait()
        api.dialog.answer(1)
        api.wait()

        api.log("used station", anvil.name, "at", anvil.tile.x, anvil.tile.z)
        api.stop("anvil cycle complete")
    end,
}
